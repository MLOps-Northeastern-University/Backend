import firebase_admin
from fastapi import HTTPException, status
from firebase_admin import auth, credentials

from app.config import settings

NOT_SIGNED_IN = HTTPException(
    status.HTTP_401_UNAUTHORIZED,
    "Missing or invalid sign-in.",
    headers={"WWW-Authenticate": "Bearer"},
)


def init_firebase():
    """Connect to Firebase once.

    Laptop: uses the key file named in FIREBASE_CREDENTIALS.
    Cloud Run: no key file; uses the service's own Google identity.
    """
    try:
        firebase_admin.get_app()
    except ValueError:
        if settings.firebase_credentials:
            firebase_admin.initialize_app(credentials.Certificate(settings.firebase_credentials))
        else:
            firebase_admin.initialize_app()


def verify_firebase_token(id_token: str) -> dict:
    """Ask Firebase whether an ID token is real, unexpired, and ours."""
    init_firebase()
    try:
        return auth.verify_id_token(id_token)
    except (ValueError, auth.InvalidIdTokenError):
        raise NOT_SIGNED_IN from None
