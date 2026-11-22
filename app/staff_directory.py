"""Staff accounts in Firebase, for the admin area (app/routers/admin.py).

The staff table (StaffAccount) is the list the admin sees and the role that counts. With
STAFF_DIRECTORY=firebase, each change is also made in Firebase: an invite creates the Firebase
account with its role claim and has Firebase email a link to choose a password; a change of role
or access updates the claim and the account, and signs the person out everywhere. With
STAFF_DIRECTORY=local (a laptop with DEV_AUTH, and tests) only the table changes.
"""
import json
import logging
import urllib.request

from app.config import settings

log = logging.getLogger("uvicorn.error")

# Firebase's own "choose a password" email, sent through the Identity Toolkit API with the web key
SEND_EMAIL_URL = "https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode?key={key}"


class DirectoryError(Exception):
    """Firebase refused, with a message for the admin."""


def uses_firebase() -> bool:
    return settings.staff_directory == "firebase"


def create_account(email: str, display_name: str, role: str) -> str | None:
    """Create the Firebase account and email the password link. Returns its uid, or None in local mode."""
    if not uses_firebase():
        return None
    from firebase_admin import auth

    from app.firebase import init_firebase

    init_firebase()
    try:
        user = auth.create_user(email=email, display_name=display_name, email_verified=False)
    except auth.EmailAlreadyExistsError:
        raise DirectoryError("An account with this email already exists.") from None
    auth.set_custom_user_claims(user.uid, {"role": role})
    send_password_email(email)
    return user.uid


def send_password_email(email: str) -> None:
    """Ask Firebase to email the person a link to choose a password. Needs FIREBASE_WEB_API_KEY;
    without it the account exists and the admin is told to send the link from the Firebase console."""
    if not settings.firebase_web_api_key:
        log.warning("FIREBASE_WEB_API_KEY is not set: no password email sent for a new staff account.")
        return
    request = urllib.request.Request(
        SEND_EMAIL_URL.format(key=settings.firebase_web_api_key),
        data=json.dumps({"requestType": "PASSWORD_RESET", "email": email}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10):
            pass
    except OSError as error:
        log.warning("Password email for a new staff account not sent: %s", type(error).__name__)


def change_account(uid: str, role: str | None, disabled: bool) -> None:
    """Set the account's role claim and whether it is turned off, and sign it out everywhere."""
    if not uses_firebase():
        return
    from firebase_admin import auth

    from app.firebase import init_firebase

    init_firebase()
    try:
        auth.set_custom_user_claims(uid, {"role": role} if role else None)
        auth.update_user(uid, disabled=disabled)
        auth.revoke_refresh_tokens(uid)
    except auth.UserNotFoundError:
        raise DirectoryError("This account no longer exists in Firebase.") from None
