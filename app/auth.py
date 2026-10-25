from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.firebase import NOT_SIGNED_IN, verify_firebase_token
from app.models import Enrollment

bearer = HTTPBearer(auto_error=False)

# Firebase accounts marked with one of these roles can use the care portal
STAFF_ROLES = {"nurse", "doctor"}


def firebase_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> dict:
    """Check 1: is this person signed in to Firebase (Google, email, ...)?"""
    if creds is None:
        raise NOT_SIGNED_IN
    if settings.dev_auth and creds.credentials.startswith("dev-"):
        # Laptop testing only (DEV_AUTH): the token itself is the account id
        return {"uid": creds.credentials, "firebase": {"sign_in_provider": "anonymous"}}
    return verify_firebase_token(creds.credentials)


def current_enrollment(
    user: dict = Depends(firebase_user),
    db: Session = Depends(get_db),
) -> Enrollment:
    """Patient check: signed in (any method) AND linked to an active patient."""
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


def current_staff(user: dict = Depends(firebase_user)) -> dict:
    """Staff check: a hospital account, signed in the hospital way,
    and marked as a nurse or doctor."""
    provider = user.get("firebase", {}).get("sign_in_provider")
    email = user.get("email", "").lower()
    domain = email.rsplit("@", 1)[-1] if "@" in email else ""

    # 1. Hospital sign-in method and hospital email (no personal Gmail)
    if provider not in settings.staff_sign_in_providers or domain not in settings.staff_email_domains:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Please sign in with your hospital account.")

    # 2. Given a staff role by an admin
    if user.get("role") not in STAFF_ROLES:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account can't use the care portal.")

    return user
