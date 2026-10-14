from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import STAFF_ROLES, current_enrollment, firebase_user
from app.config import settings
from app.db import get_db
from app.models import Enrollment, utc_now
from app.packs import load_pack
from app.schemas import CarePlanResponse, EnrollRequest, EnrollResponse, PushTokenRequest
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
def get_care_plan(enrollment: Enrollment = Depends(current_enrollment)):
    """Everything the app needs to look after this patient: their diseases and
    one condition pack per disease (what data to read, which questions to ask,
    which safety rules to run). Care team, prescriptions, appointments, and
    lab results are empty until the care portal can add them."""
    patient = enrollment.patient
    return CarePlanResponse(
        patient_name=patient.full_name,
        conditions=patient.conditions,
        monitoring_days=enrollment.monitoring_days,
        enrolled_at=enrollment.enrolled_at,
        packs=[load_pack(condition) for condition in patient.conditions],
    )
