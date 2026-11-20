from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, contains_eager

from app import push
from app.auth import current_staff
from app.db import get_db
from app.enrollment import create_patient_with_code
from app.medicines import current_medicines, replace_prescription
from app.models import Enrollment, Patient, as_utc
from app.schemas import (
    CreatePatientRequest,
    CreatePatientResponse,
    EnrollmentStatus,
    MedicineOut,
    PatientDetail,
    PatientList,
    PatientSummary,
    PrescriptionUpdate,
    UpdatePatientRequest,
)

router = APIRouter(prefix="/v1/staff", tags=["Care portal"])

STAFF_ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Not a hospital account, or not a nurse or doctor"},
}


def code_has_expired(enrollment: Enrollment) -> bool:
    """True when the patient never used their code and it has run out."""
    if enrollment.status != "pending":
        return False
    expires = as_utc(enrollment.code_expires_at)
    return expires is None or expires < datetime.now(UTC)


@router.post(
    "/patients",
    status_code=status.HTTP_201_CREATED,
    response_model=CreatePatientResponse,
    responses=STAFF_ERRORS,
)
def create_patient(
    body: CreatePatientRequest,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """At discharge: create the patient and a one-time code for the discharge
    sheet. The code is shown only in this response, so print it right away."""
    patient, code = create_patient_with_code(
        db,
        full_name=body.full_name,
        phone=body.phone,
        age=body.age,
        sex=body.sex,
        conditions=body.conditions,
        monitoring_days=body.monitoring_days,
        created_by=staff["uid"],
        affected_side=body.affected_side,
        dbs=body.dbs,
    )
    # A doctor who registers the patient is their doctor in the app. A nurse is not, and an email is not a
    # name to show a patient; the clinic's name, phone and hours come from the settings (care_team_for).
    if staff.get("role") == "doctor" and staff.get("name"):
        patient.enrollment.care_team = [{"doctor": staff["name"]}]
        db.commit()
    return CreatePatientResponse(
        patient_id=patient.id,
        one_time_code=code,
        code_expires_at=patient.enrollment.code_expires_at,
        conditions=patient.conditions,
        monitoring_days=patient.enrollment.monitoring_days,
    )


@router.get("/patients", response_model=PatientList, responses=STAFF_ERRORS)
def list_patients(
    status_filter: EnrollmentStatus | None = Query(
        default=None, alias="status", description="Only show pending, active, or ended patients"
    ),
    search: str | None = Query(default=None, max_length=100, description="Part of the patient's name"),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """The dashboard's patient list, newest first. Once risk scores exist,
    this will sort by risk instead."""
    filters = []
    if status_filter:
        filters.append(Enrollment.status == status_filter)
    if search and search.strip():
        filters.append(Patient.full_name.ilike(f"%{search.strip()}%"))

    # How many patients match, for page numbers in the dashboard
    total = db.scalar(
        select(func.count(Patient.id)).join(Patient.enrollment).where(*filters)
    )

    # One page of matching patients, each with their enrollment
    patients = db.scalars(
        select(Patient)
        .join(Patient.enrollment)
        .options(contains_eager(Patient.enrollment))
        .where(*filters)
        .order_by(Patient.created_at.desc())
        .limit(limit)
        .offset(offset)
    ).all()

    return PatientList(
        total=total,
        patients=[
            PatientSummary(
                id=patient.id,
                full_name=patient.full_name,
                conditions=patient.conditions,
                status=patient.enrollment.status,
                code_expired=code_has_expired(patient.enrollment),
                created_at=patient.created_at,
                enrolled_at=patient.enrollment.enrolled_at,
            )
            for patient in patients
        ],
    )


@router.get(
    "/patients/{patient_id}",
    response_model=PatientDetail,
    responses={**STAFF_ERRORS, 404: {"description": "No patient with this ID"}},
)
def get_patient(
    patient_id: UUID,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """One patient's page in the dashboard."""
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")

    enrollment = patient.enrollment
    enrolled_at = as_utc(enrollment.enrolled_at)
    monitoring_ends_at = (
        enrolled_at + timedelta(days=enrollment.monitoring_days) if enrolled_at else None
    )

    return PatientDetail(
        id=patient.id,
        full_name=patient.full_name,
        phone=patient.phone,
        age=patient.age,
        sex=patient.sex,
        conditions=patient.conditions,
        created_at=patient.created_at,
        created_by=patient.created_by,
        affected_side=patient.affected_side,
        dbs=patient.dbs,
        status=enrollment.status,
        code_expired=code_has_expired(enrollment),
        code_expires_at=enrollment.code_expires_at,
        enrolled_at=enrollment.enrolled_at,
        monitoring_days=enrollment.monitoring_days,
        monitoring_ends_at=monitoring_ends_at,
        push_notifications_on=enrollment.push_token is not None,
        prescription=current_medicines(db, patient.id),
    )


@router.patch(
    "/patients/{patient_id}",
    response_model=PatientDetail,
    responses={
        **STAFF_ERRORS,
        404: {"description": "No patient with this ID"},
        409: {"description": "Monitoring has ended, so its length can't change"},
    },
)
def update_patient(
    patient_id: UUID,
    body: UpdatePatientRequest,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Correct the patient's name or phone, change how long monitoring lasts, or set what the
    care team knows later (for Parkinson's, the side it affects more and DBS).
    Only the fields sent change. Returns the patient's page, as GET does."""
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")

    changes = body.model_dump(exclude_unset=True)
    if "monitoring_days" in changes:
        set_monitoring_days(patient.enrollment, changes.pop("monitoring_days"))
    for field, value in changes.items():
        setattr(patient, field, value)
    db.commit()
    push.notify(patient.enrollment, push.CARE_PLAN_CHANGED)
    return get_patient(patient_id, staff, db)


def set_monitoring_days(enrollment: Enrollment, days: int) -> None:
    """Monitoring can't change once it has ended, or end before today."""
    if enrollment.status == "ended":
        raise HTTPException(status.HTTP_409_CONFLICT, "Monitoring has ended, so its length is fixed.")
    enrolled_at = as_utc(enrollment.enrolled_at)
    if enrolled_at is not None:
        today = (datetime.now(UTC) - enrolled_at) // timedelta(days=1) + 1   # day 1 is enrollment day
        if days < today:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"They're on day {today} already, so monitoring can't be shorter than {today} days.",
            )
    enrollment.monitoring_days = days


@router.put(
    "/patients/{patient_id}/prescription",
    response_model=list[MedicineOut],
    responses={**STAFF_ERRORS, 404: {"description": "No patient with this ID"}},
)
def set_prescription(
    patient_id: UUID,
    body: PrescriptionUpdate,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Replace the patient's medicines with this list. The old ones are kept
    as history, marked as ended. Returns the new list with each medicine's id."""
    if db.get(Patient, patient_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")

    medicines = replace_prescription(db, patient_id, body.medicines, prescribed_by=staff["uid"])
    patient = db.get(Patient, patient_id)
    push.notify(patient.enrollment if patient else None, push.CARE_PLAN_CHANGED)
    return medicines
