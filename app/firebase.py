import firebase_admin
from fastapi import HTTPException, status
from firebase_admin import auth, credentials

from app.config import settings

NOT_SIGNED_IN = HTTPException(
    status.HTTP_401_UNAUTHORIZED,
    "Missing or invalid sign-in.",
    headers={"WWW-Authenticate": "Bearer"},
)


def firebase_options() -> dict | None:
    """The Firebase project to use, when FIREBASE_PROJECT_ID names one. Without it, Firebase takes
    the key file's project, or on Cloud Run the service's own project."""
    if settings.firebase_project_id:
        return {"projectId": settings.firebase_project_id}
    return None


def init_firebase():
    """Connect to Firebase once.

    Laptop: uses the key file named in FIREBASE_CREDENTIALS.
    Cloud Run: no key file; uses the service's own Google identity, in the Firebase project
    FIREBASE_PROJECT_ID names (the identity is given its roles there).
    """
    try:
        firebase_admin.get_app()
    except ValueError:
        key = credentials.Certificate(settings.firebase_credentials) if settings.firebase_credentials else None
        firebase_admin.initialize_app(key, options=firebase_options())


def verify_firebase_token(id_token: str) -> dict:
    """Ask Firebase whether an ID token is real, unexpired, and ours."""
    init_firebase()
    try:
        return auth.verify_id_token(id_token)
    except (ValueError, auth.InvalidIdTokenError):
        raise NOT_SIGNED_IN from None
