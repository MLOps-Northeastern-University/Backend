from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import STAFF_ROLES, current_enrollment, firebase_user
from app.config import settings
from app.db import get_db
from app.medicines import current_medicines
from app.models import (
    DoseEvent,
    Enrollment,
    Prescription,
    QuestionnaireResponse,
    Recording,
    utc_now,
)
from app.packs import check_answers, load_pack
from app.schemas import (
    CarePlanResponse,
    DosesSaved,
    DoseUpload,
    EnrollRequest,
    EnrollResponse,
    PushTokenRequest,
    RecordingSaved,
    RecordingUpload,
    ResponseSaved,
    ResponseUpload,
)
from app.security import hash_secret, normalize_code

router = APIRouter(prefix="/v1", tags=["Patient app"])

INVALID_CODE = "This code is invalid or has expired. Ask your care team for a new one."

PATIENT_ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Account not linked to a patient, or monitoring ended"},
}


@router.post(
    "/enroll",
    response_model=EnrollResponse,
    responses={
        400: {"description": "Code invalid, already used, or expired"},
        401: {"description": "Not signed in to Firebase"},
        403: {"description": "Staff account, or email not verified (if required)"},
        409: {"description": "This account is already linked to a patient"},
    },
)
def enroll(
    body: EnrollRequest,
    user: dict = Depends(firebase_user),
    db: Session = Depends(get_db),
):
    """First login: link the signed-in Firebase account to a patient,
    using the one-time code from the discharge sheet."""
    uid = user["uid"]

    # Staff accounts are for the care portal, not for patients
    if user.get("role") in STAFF_ROLES:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Staff accounts can't be linked to a patient.")

    if settings.require_verified_email and not user.get("email_verified", False):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Please verify your email address first.")

    # One account can only be linked to one patient
    if db.scalar(select(Enrollment).where(Enrollment.firebase_uid == uid)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This account is already linked to a patient.")

    # Find the enrollment with this code
    code_hash = hash_secret(normalize_code(body.code))
    enrollment = db.scalar(select(Enrollment).where(Enrollment.code_hash == code_hash))

    # Unknown or already used code
    if enrollment is None or enrollment.status != "pending":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_CODE)

    # Expired code
    expires = enrollment.code_expires_at
    if expires is not None and expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    if expires is None or expires < datetime.now(UTC):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_CODE)

    # Link the account and use up the code
    enrollment.firebase_uid = uid
    enrollment.status = "active"
    enrollment.enrolled_at = utc_now()
    enrollment.code_hash = None
    enrollment.code_expires_at = None
    db.commit()

    patient = enrollment.patient
    return EnrollResponse(
        patient_name=patient.full_name,
        conditions=patient.conditions,
        monitoring_days=enrollment.monitoring_days,
    )


@router.post("/me/push-token", status_code=status.HTTP_204_NO_CONTENT, responses=PATIENT_ERRORS)
def save_push_token(
    body: PushTokenRequest,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save this phone's Firebase Cloud Messaging token, so the API can send
    it notifications. The app calls this after enrolling, and again whenever
    Firebase gives the phone a new token."""
    enrollment.push_token = body.push_token
    enrollment.push_token_updated_at = utc_now()
    db.commit()


@router.get("/me/care-plan", response_model=CarePlanResponse, responses=PATIENT_ERRORS)
def get_care_plan(
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Everything the app needs to look after this patient: their diseases,
    one condition pack per disease (what data to read, which questions to ask,
    which safety rules to run), and their current medicines with dose times.
    Care team, appointments, and lab results are empty until the care portal
    can add them."""
    patient = enrollment.patient
    return CarePlanResponse(
        patient_name=patient.full_name,
        conditions=patient.conditions,
        monitoring_days=enrollment.monitoring_days,
        enrolled_at=enrollment.enrolled_at,
        packs=[load_pack(condition) for condition in patient.conditions],
        prescriptions=current_medicines(db, patient.id),
    )


@router.post(
    "/me/recordings",
    status_code=status.HTTP_201_CREATED,
    response_model=RecordingSaved,
    responses={
        **PATIENT_ERRORS,
        403: {"description": "Not linked to a patient, monitoring ended, or not a Parkinson's patient"},
    },
)
def upload_recording(
    body: RecordingUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save one movement task recorded by the watch (accelerometer samples).
    Only for patients monitored for Parkinson's."""
    if "parkinsons" not in enrollment.patient.conditions:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "Movement recordings are only for Parkinson's patients."
        )

    recording = Recording(
        patient_id=enrollment.patient_id,
        device=body.device,
        wrist=body.wrist,
        side=body.side,
        task=body.task,
        task_start=body.task_start,
        task_end=body.task_end,
        sampling_rate_hz=body.sampling_rate_hz,
        samples=[sample.model_dump() for sample in body.samples],
    )
    db.add(recording)
    db.commit()
    return RecordingSaved(id=recording.id, sample_count=len(body.samples))


@router.post(
    "/me/responses",
    status_code=status.HTTP_201_CREATED,
    response_model=ResponseSaved,
    responses={
        **PATIENT_ERRORS,
        422: {"description": "Not one of this patient's conditions, or answers don't fit the pack"},
    },
)
def upload_responses(
    body: ResponseUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save the patient's answers to one condition's daily questions."""
    if body.condition not in enrollment.patient.conditions:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "This patient isn't monitored for that condition."
        )

    pack = load_pack(body.condition)
    problem = check_answers(pack, body.answers)
    if problem:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problem)

    response = QuestionnaireResponse(
        patient_id=enrollment.patient_id,
        condition=body.condition,
        pack_version=pack["version"],
        answers=body.answers,
        answered_at=body.answered_at,
    )
    db.add(response)
    db.commit()
    return ResponseSaved(id=response.id, condition=response.condition, pack_version=response.pack_version)


@router.post(
    "/me/doses",
    status_code=status.HTTP_201_CREATED,
    response_model=DosesSaved,
    responses={**PATIENT_ERRORS, 422: {"description": "A medicine that isn't this patient's"}},
)
def upload_doses(
    body: DoseUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save when the patient took their medicines. The name and dose come from
    the prescription, so the phone sends only which medicine and when."""
    sent_ids = {dose.medicine_id for dose in body.doses}

    # Which of these medicines were prescribed to this patient (now or earlier)
    own_ids = set(
        db.scalars(
            select(Prescription.id).where(
                Prescription.patient_id == enrollment.patient_id,
                Prescription.id.in_(sent_ids),
            )
        )
    )
    if sent_ids - own_ids:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "One or more medicines aren't on this patient's prescription."
        )

    db.add_all(
        DoseEvent(patient_id=enrollment.patient_id, medicine_id=dose.medicine_id, taken_at=dose.taken_at)
        for dose in body.doses
    )
    db.commit()
    return DosesSaved(saved=len(body.doses))
