from datetime import UTC, datetime, timedelta
from uuid import UUID

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, contains_eager

from app.audit import record
from app.auth import current_doctor, current_staff
from app.chunk_copies import chunk_copies
from app.config import settings
from app.engine_store import delete_patient as delete_engine_hours
from app.clinic import AlertThresholds, thresholds_for
from app.db import get_db
from app.enrollment import create_patient_with_code
from app.flags import flag_for, group_of, urgency
from app.medicines import current_medicines, replace_prescription
from app.models import Enrollment, Patient, as_utc, utc_now
from app.patient_data import DEFAULT_WATCH_SETTINGS
from app.push import notify, notify_token
from app.retention import delete_for_good, end_now
from app.scoring.pace import LIVE_PACE, pace_of
from app.schemas import (
    CreatePatientRequest,
    CreatePatientResponse,
    EnrollmentStatus,
    FlagGroup,
    MedicineOut,
    PatientDetail,
    PatientFlagOut,
    PatientList,
    PatientSearch,
    PatientSummary,
    PrescriptionUpdate,
    PatientUpdate,
)

router = APIRouter(prefix="/v1/staff", tags=["Care portal"])

STAFF_ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Not a hospital account, or not a nurse or doctor"},
}
NOT_FOUND = {404: {"description": "No patient with this ID"}}


class CarePlan(BaseModel):
    """The watch wrist and the alert thresholds (Careportal's CarePlan), and how often the hours are scored."""

    watch_wrist: Literal["left", "right"] | None
    alert_thresholds: AlertThresholds
    uses_clinic_defaults: bool
    # Minutes between scorings of the hour so far (app/scoring/pace.py), and whether Live mode
    # (PUT /v1/staff/patients/{id}/live) has it at a minute, with the watch sending a chunk a minute.
    scoring_pace_minutes: int = 60
    live: bool = False
    updated_at: datetime | None
    updated_by: str | None


class CarePlanUpdate(BaseModel):
    watch_wrist: Literal["left", "right"]
    alert_thresholds: AlertThresholds


class LiveMode(BaseModel):
    on: bool


class EndMonitoring(BaseModel):
    reason: str = Field(min_length=1, max_length=500)


class DeletePatient(BaseModel):
    """The patient's full name, typed by the doctor as they see it, to confirm. In the body, so it
    stays out of URLs and logs."""

    confirm_name: str = Field(min_length=1, max_length=200)


def find_patient(db: Session, patient_id: UUID) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")
    return patient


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
    record(db, staff, "patient.registered", patient_id=patient.id)
    db.commit()
    return CreatePatientResponse(
        patient_id=patient.id,
        one_time_code=code,
        code_expires_at=patient.enrollment.code_expires_at,
        conditions=patient.conditions,
        monitoring_days=patient.enrollment.monitoring_days,
    )


def patient_page(
    db: Session,
    search: str | None,
    status_filter: str | None,
    flag_group: str | None,
    limit: int,
    offset: int,
    archived: bool = False,
) -> PatientList:
    """One page of the list: most urgent first (needs review, data issues, stable, then patients
    not being monitored), then by name. Flags are worked out for every matching patient before
    paging, which is fine for a clinic's list of a few hundred."""
    filters = [Patient.archived_at.is_not(None) if archived else Patient.archived_at.is_(None)]
    if status_filter:
        filters.append(Enrollment.status == status_filter)
    if search and search.strip():
        filters.append(Patient.full_name.ilike(f"%{search.strip()}%"))

    patients = db.scalars(
        select(Patient).join(Patient.enrollment).options(contains_eager(Patient.enrollment)).where(*filters)
    ).all()
    rows = []
    for patient in patients:
        flag = flag_for(db, patient)
        if flag_group and group_of(flag) != flag_group:
            continue
        rows.append((patient, flag))
    rows.sort(key=lambda row: (urgency(row[1]), row[0].full_name.lower(), row[0].created_at))

    return PatientList(
        total=len(rows),
        patients=[
            PatientSummary(
                id=patient.id,
                full_name=patient.full_name,
                conditions=patient.conditions,
                status=patient.enrollment.status,
                code_expired=code_has_expired(patient.enrollment),
                created_at=patient.created_at,
                enrolled_at=patient.enrollment.enrolled_at,
                age=patient.age,
                sex=patient.sex,
                flag=PatientFlagOut(**flag.model_dump()) if flag else None,
                archived_at=patient.archived_at,
            )
            for patient, flag in rows[offset : offset + limit]
        ],
    )


@router.get("/patients", response_model=PatientList, responses=STAFF_ERRORS)
def list_patients(
    status_filter: EnrollmentStatus | None = Query(
        default=None, alias="status", description="Only show pending, active, or ended patients"
    ),
    search: str | None = Query(default=None, max_length=100, description="Part of the patient's name"),
    flag_group: FlagGroup | None = Query(default=None, description="Only patients who need review, or have a data issue"),
    archived: bool = Query(default=False, description="Only archived patients (default: only the others)"),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """The dashboard's patient list, most urgent first. A search here puts the name in the URL;
    POST /v1/staff/patients/search keeps it out of logs. Archived patients only with archived=true."""
    return patient_page(db, search, status_filter, flag_group, limit, offset, archived)


@router.post("/patients/search", response_model=PatientList, responses=STAFF_ERRORS)
def search_patients(body: PatientSearch, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """The same list as GET /v1/staff/patients, with the search in the body."""
    return patient_page(db, body.search, body.status, body.flag_group, body.limit, body.offset, body.archived)


def patient_detail(db: Session, patient: Patient) -> PatientDetail:
    enrollment = patient.enrollment
    enrolled_at = as_utc(enrollment.enrolled_at)
    monitoring_ends_at = (
        enrolled_at + timedelta(days=enrollment.monitoring_days) if enrolled_at else None
    )
    # Stopped early (by staff, or by the patient in the app): it ended then, not when it would have.
    ended_at = as_utc(enrollment.ended_at) if enrollment.ended_at else None
    if enrollment.status == "ended" and ended_at and (monitoring_ends_at is None or ended_at < monitoring_ends_at):
        monitoring_ends_at = ended_at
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
        archived_at=patient.archived_at,
    )


@router.get("/patients/{patient_id}", response_model=PatientDetail, responses={**STAFF_ERRORS, **NOT_FOUND})
def get_patient(
    patient_id: UUID,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """One patient's page in the dashboard."""
    patient = find_patient(db, patient_id)
    record(db, staff, "patient.viewed", patient_id=patient.id)
    db.commit()
    return patient_detail(db, patient)


def days_monitored(enrollment: Enrollment) -> int:
    """Days of monitoring so far, counting today: monitoring can't be shortened below this."""
    enrolled = as_utc(enrollment.enrolled_at)
    if enrolled is None:
        return 0
    return (utc_now() - enrolled).days + 1


@router.patch(
    "/patients/{patient_id}",
    response_model=PatientDetail,
    responses={
        **STAFF_ERRORS,
        **NOT_FOUND,
        409: {"description": "Monitoring has ended, so its length can't change"},
        422: {"description": "A field isn't valid, or monitoring would be shorter than the days already monitored"},
    },
)
def update_patient(
    patient_id: UUID,
    body: PatientUpdate,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Correct the name or phone, change the monitoring days, or set what the care team knows later:
    for Parkinson's, the side it affects more and DBS. Only the fields sent change. Returns the
    patient's page, as GET does."""
    patient = find_patient(db, patient_id)
    changes = body.model_dump(exclude_unset=True)
    enrollment = patient.enrollment
    if "monitoring_days" in changes:
        if enrollment.status == "ended":
            raise HTTPException(status.HTTP_409_CONFLICT, "Monitoring has ended, so its length can no longer change.")
        done = days_monitored(enrollment)
        if changes["monitoring_days"] < done:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"Monitoring can't be shorter than the {done} days already monitored.",
            )
        enrollment.monitoring_days = changes.pop("monitoring_days")
        changes["monitoring_days"] = enrollment.monitoring_days
    for field, value in changes.items():
        if field != "monitoring_days":
            setattr(patient, field, value)
    if changes:
        # Which fields, not their values: the audit log holds no personal details
        record(db, staff, "patient.updated", patient_id=patient.id, detail=", ".join(sorted(changes)))
    db.commit()
    # The app shows the name, the phone number and the days left
    if changes.keys() & {"monitoring_days", "full_name", "phone"}:
        notify(db, patient.id, "care_plan_changed")
    return patient_detail(db, patient)


@router.put(
    "/patients/{patient_id}/prescription",
    response_model=list[MedicineOut],
    responses={**STAFF_ERRORS, **NOT_FOUND},
)
def set_prescription(
    patient_id: UUID,
    body: PrescriptionUpdate,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Replace the patient's medicines with this list. The old ones are kept
    as history, marked as ended. Returns the new list with each medicine's id."""
    find_patient(db, patient_id)
    record(db, staff, "prescription.replaced", patient_id=patient_id)
    medicines = replace_prescription(db, patient_id, body.medicines, prescribed_by=staff["uid"])
    notify(db, patient_id, "care_plan_changed")
    return medicines


# ---------- Care plan and ending monitoring ----------


def care_plan_of(db: Session, enrollment: Enrollment) -> CarePlan:
    thresholds, defaults = thresholds_for(db, enrollment)
    wrist = (enrollment.watch_settings or {}).get("wrist")
    return CarePlan(
        watch_wrist=wrist if wrist in ("left", "right") else None,
        alert_thresholds=thresholds,
        uses_clinic_defaults=defaults,
        scoring_pace_minutes=pace_of(enrollment.patient),
        live=enrollment.scoring_pace_minutes == LIVE_PACE,
        updated_at=enrollment.care_plan_updated_at,
        updated_by=enrollment.care_plan_updated_by,
    )


@router.get("/patients/{patient_id}/care-plan", response_model=CarePlan, responses={**STAFF_ERRORS, **NOT_FOUND})
def get_care_plan(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """The watch wrist and the alert thresholds, with who changed them last. The clinic's
    defaults (uses_clinic_defaults) until someone sets the patient's own."""
    return care_plan_of(db, find_patient(db, patient_id).enrollment)


@router.put("/patients/{patient_id}/care-plan", response_model=CarePlan, responses={**STAFF_ERRORS, **NOT_FOUND})
def replace_care_plan(
    patient_id: UUID, body: CarePlanUpdate, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Replace both. The watch wrist goes to the phone in the care plan's watch settings."""
    enrollment = find_patient(db, patient_id).enrollment
    old_wrist = (enrollment.watch_settings or {}).get("wrist")
    enrollment.watch_settings = {**DEFAULT_WATCH_SETTINGS, **(enrollment.watch_settings or {}), "wrist": body.watch_wrist}
    enrollment.alert_thresholds = body.alert_thresholds.model_dump()
    enrollment.care_plan_updated_at = utc_now()
    enrollment.care_plan_updated_by = (staff.get("name") or staff.get("email") or "Care team")[:200]
    record(db, staff, "care_plan.replaced", patient_id=patient_id)
    db.commit()
    if old_wrist != body.watch_wrist:
        notify(db, patient_id, "care_plan_changed")
    return care_plan_of(db, enrollment)


@router.put(
    "/patients/{patient_id}/live",
    response_model=CarePlan,
    responses={**STAFF_ERRORS, **NOT_FOUND, 409: {"description": "Not a Parkinson's patient: no watch"}},
)
def set_live_mode(patient_id: UUID, body: LiveMode, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Live mode, for showing the watch streaming: on, the watch sends a chunk every minute and the
    hour so far is scored every minute; off, back to the defaults (10-minute chunks, SCORING_PACE_MINUTES).
    The phone hears of it as a care plan change and takes the new chunk length."""
    patient = find_patient(db, patient_id)
    enrollment = patient.enrollment
    if enrollment is None or "parkinsons" not in (patient.conditions or []):
        raise HTTPException(status.HTTP_409_CONFLICT, "Live mode is for Parkinson's patients, who wear the watch.")
    watch = {**DEFAULT_WATCH_SETTINGS, **(enrollment.watch_settings or {})}
    chunk_minutes = LIVE_PACE if body.on else DEFAULT_WATCH_SETTINGS["chunk_minutes"]
    changed = watch["chunk_minutes"] != chunk_minutes
    enrollment.watch_settings = {**watch, "chunk_minutes": chunk_minutes}
    enrollment.scoring_pace_minutes = LIVE_PACE if body.on else None
    record(db, staff, "care_plan.replaced", patient_id=patient_id, detail=f"live mode {'on' if body.on else 'off'}")
    db.commit()
    if changed:
        notify(db, patient_id, "care_plan_changed")
    return care_plan_of(db, enrollment)


@router.post(
    "/patients/{patient_id}/end-monitoring",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={**STAFF_ERRORS, **NOT_FOUND, 409: {"description": "Monitoring isn't active"}},
)
def end_monitoring_now(
    patient_id: UUID, body: EndMonitoring, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """End monitoring now, with the reason for the record. The phone is told at once (a push) and
    deletes its data; the server deletes the monitoring data after DATA_RETENTION_DAYS."""
    enrollment = find_patient(db, patient_id).enrollment
    if enrollment.status != "active":
        raise HTTPException(status.HTTP_409_CONFLICT, "Only active monitoring can be ended.")
    token = end_now(enrollment, "care_team", body.reason.strip())
    # The reason stays with the patient's record; it may be clinical, so not in the log
    record(db, staff, "monitoring.ended", patient_id=patient_id)
    db.commit()
    notify_token(token, "enrollment_ended")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------- Archive, restore, delete ----------


@router.post(
    "/patients/{patient_id}/archive",
    response_model=PatientDetail,
    responses={**STAFF_ERRORS, **NOT_FOUND, 409: {"description": "Monitoring is active, or already archived"}},
)
def archive_patient(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Archive a patient: out of the patient list, the notifications, the inbox and the appointment
    queue, with every record kept. Not while monitoring is active: end it first. The nightly job also
    archives patients ARCHIVE_AFTER_DAYS (1) after their monitoring ends. A code the patient
    hasn't used stops working. POST .../restore undoes it."""
    patient = find_patient(db, patient_id)
    if patient.archived_at is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This patient is already archived.")
    enrollment = patient.enrollment
    if enrollment.status == "active":
        raise HTTPException(status.HTTP_409_CONFLICT, "End monitoring before archiving this patient.")
    if enrollment.status == "pending":
        enrollment.code_hash = None
        enrollment.code_expires_at = None
    patient.archived_at = utc_now()
    patient.archived_by = staff.get("uid")
    record(db, staff, "patient.archived", patient_id=patient.id)
    db.commit()
    return patient_detail(db, patient)


@router.post(
    "/patients/{patient_id}/restore",
    response_model=PatientDetail,
    responses={**STAFF_ERRORS, **NOT_FOUND, 409: {"description": "Not archived"}},
)
def restore_patient(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Bring an archived patient back into the lists. A patient who never enrolled needs a new code,
    as archiving cancelled theirs."""
    patient = find_patient(db, patient_id)
    if patient.archived_at is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This patient isn't archived.")
    patient.archived_at = None
    patient.archived_by = None
    patient.restored_at = utc_now()
    record(db, staff, "patient.restored", patient_id=patient.id)
    db.commit()
    return patient_detail(db, patient)


@router.post(
    "/patients/{patient_id}/delete",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        401: {"description": "Not signed in to Firebase"},
        403: {"description": "Not a doctor"},
        **NOT_FOUND,
        409: {"description": "Not archived yet"},
        422: {"description": "The name typed doesn't match"},
    },
)
def delete_patient(
    patient_id: UUID, body: DeletePatient, doctor: dict = Depends(current_doctor), db: Session = Depends(get_db)
):
    """Delete an archived patient for good, doctors only: every record (monitoring data, the clinical
    record, the enrollment, the patient), the stored watch data and the engine's hours. It can't be
    undone. The doctor types the patient's full name to confirm. The audit log keeps one entry, IDs only."""
    patient = find_patient(db, patient_id)
    if patient.archived_at is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Archive this patient before deleting them.")
    if body.confirm_name.strip().casefold() != patient.full_name.strip().casefold():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "The name doesn't match this patient's.")
    copies = chunk_copies()
    if copies is not None:
        copies.delete_patient(patient.id)
    if settings.engine_store:
        delete_engine_hours(settings.engine_store, patient.id)
    counts = delete_for_good(db, patient)
    record(db, doctor, "patient.deleted", patient_id=patient_id, detail=f"{sum(counts.values())} rows")
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
