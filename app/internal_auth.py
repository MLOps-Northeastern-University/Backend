"""The check on /internal/ calls: only Google's own schedulers and queues, on our behalf.

The API is public (it checks each Firebase sign-in itself, MLModel infra/backend_run.tf), so its
internal endpoints check something else: a Google ID token for INTERNAL_CALLER (the backend-scheduler
account, which Cloud Scheduler and Cloud Tasks sign their calls as), made for INTERNAL_URL (this
API's address). Any other token, or none, is refused. Unset, the internal endpoints refuse every call.
"""
from functools import lru_cache

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

bearer = HTTPBearer(auto_error=False)


@lru_cache
def _request():
    """A transport that keeps Google's signing certificates for as long as Google says to."""
    import cachecontrol
    import google.auth.transport.requests
    import requests

    return google.auth.transport.requests.Request(session=cachecontrol.CacheControl(requests.Session()))


def verify_google_token(token: str, audience: str) -> dict:
    """The token's claims, if Google signed it for audience and it hasn't expired; ValueError if not."""
    import google.oauth2.id_token

    return google.oauth2.id_token.verify_oauth2_token(token, _request(), audience=audience)


def internal_caller(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    """The caller's account, when it's INTERNAL_CALLER with a valid token for INTERNAL_URL."""
    if not settings.internal_url or not settings.internal_caller:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Internal calls are off (INTERNAL_URL, INTERNAL_CALLER).")
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "A Google ID token is needed.")
    try:
        claims = verify_google_token(creds.credentials, settings.internal_url)
    except ValueError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "The token isn't valid for this API.") from None
    if claims.get("email") != settings.internal_caller or not claims.get("email_verified"):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not an internal caller.")
    return claims["email"]
