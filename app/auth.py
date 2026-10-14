from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.firebase import NOT_SIGNED_IN, verify_firebase_token
from app.models import Enrollment

bearer = HTTPBearer(auto_error=False)


def firebase_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> dict:
    """Check 1: is this person signed in to Firebase (Google, email, ...)?"""
    if creds is None:
        raise NOT_SIGNED_IN
    return verify_firebase_token(creds.credentials)


def current_enrollment(
    user: dict = Depends(firebase_user),
    db: Session = Depends(get_db),
) -> Enrollment:
    """Check 2: is this signed-in person linked to an active patient?"""
    enrollment = db.scalar(select(Enrollment).where(Enrollment.firebase_uid == user["uid"]))

    if enrollment is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "This account isn't linked to a patient yet. "
            "Enter the code from your discharge sheet.",
        )
    if enrollment.status != "active":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Monitoring for this account has ended.")

    return enrollment
