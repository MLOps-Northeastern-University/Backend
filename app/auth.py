from datetime import timedelta

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.firebase import NOT_SIGNED_IN, verify_firebase_token
from app.models import Enrollment, StaffAccount, utc_now

bearer = HTTPBearer(auto_error=False)

# Firebase accounts marked with one of these roles can use the care portal
STAFF_ROLES = {"nurse", "doctor", "admin"}
# Of those, the ones that see patients. Admins manage accounts, models and settings, and see no
# patient data.
CLINICIAN_ROLES = {"nurse", "doctor"}
# A sign-in counts as a new one (and is written to the audit log) after this long away
NEW_SIGN_IN_AFTER = timedelta(hours=8)

# Laptop testing only (DEV_AUTH): "dev-staff:<email>" signs in as a care team
# member with that email, so the care portal can use a local API before the
# team's Firebase project is set up. The role comes from the email's first
# word: nurse.* is a nurse, admin.* an admin, anything else a doctor.
DEV_STAFF_PREFIX = "dev-staff:"


def dev_staff_user(token: str) -> dict:
    email = token.removeprefix(DEV_STAFF_PREFIX).strip().lower()
    local = email.split("@", 1)[0]
    role = next((r for r in ("nurse", "admin") if local.startswith(r)), "doctor")
    return {
        "uid": token[:128],
        "email": email,
        "name": local.replace(".", " ").title() or "Dev staff",
        "role": role,
        "firebase": {"sign_in_provider": "password"},
    }


def firebase_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> dict:
    """Check 1: is this person signed in to Firebase (Google, email, ...)?"""
    if creds is None:
        raise NOT_SIGNED_IN
    if settings.dev_auth and creds.credentials.startswith(DEV_STAFF_PREFIX):
        return dev_staff_user(creds.credentials)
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


def hospital_user(user: dict = Depends(firebase_user), db: Session = Depends(get_db)) -> dict:
    """Staff check 1: a hospital account, signed in the hospital way. Its staff row (app/models.py
    StaffAccount) is made on the first sign-in, and its role and disabled flag win over the token's,
    so an admin's change takes effect at once rather than when the token runs out."""
    provider = user.get("firebase", {}).get("sign_in_provider")
    email = user.get("email", "").lower()
    domain = email.rsplit("@", 1)[-1] if "@" in email else ""

    # Hospital sign-in method and hospital email (no personal Gmail)
    if provider not in settings.staff_sign_in_providers or domain not in settings.staff_email_domains:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Please sign in with your hospital account.")

    token_role = user.get("role") if user.get("role") in STAFF_ROLES else None
    account = db.get(StaffAccount, user["uid"])
    now = utc_now()
    if account is None:
        account = StaffAccount(
            uid=user["uid"],
            email=email,
            display_name=(user.get("name") or email.split("@", 1)[0])[:100],
            role=token_role,
        )
        db.add(account)
        try:
            db.flush()
        except IntegrityError:
            # Two first requests at once, or the email moved to a new account: use what is there
            db.rollback()
            account = db.get(StaffAccount, user["uid"])
            if account is None:
                raise HTTPException(status.HTTP_409_CONFLICT, "Another account uses this email.") from None
    elif not account.managed:
        account.role = token_role
    if account.disabled:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account has been turned off.")

    last = account.last_sign_in_at
    if last is not None and last.tzinfo is None:
        last = last.replace(tzinfo=now.tzinfo)
    if last is None or now - last > NEW_SIGN_IN_AFTER:
        from app.audit import record  # here, since app.audit needs this module's names

        record(db, {**user, "email": email, "name": account.display_name}, "signed_in")
    if last is None or now - last > timedelta(minutes=5):
        account.last_sign_in_at = now
    db.commit()

    return {**user, "email": email, "name": account.display_name, "role": account.role}


def current_staff(user: dict = Depends(hospital_user)) -> dict:
    """Staff check 2, for anything showing patients: a nurse or doctor."""
    if user.get("role") not in CLINICIAN_ROLES:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account can't use the care portal.")
    return user


def current_doctor(user: dict = Depends(current_staff)) -> dict:
    """Staff check 3, for what only a doctor may do, such as deleting a patient for good."""
    if user.get("role") != "doctor":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only doctors can do this.")
    return user


def current_admin(user: dict = Depends(hospital_user)) -> dict:
    """Staff check 2, for the admin area: an admin."""
    if user.get("role") != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only admins can do this.")
    return user
