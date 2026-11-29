"""Queueing a call to this API in Cloud Tasks (SCORING_QUEUE), for the scoring dispatch.

Each task is an HTTP POST back to the API, carrying a Google ID token for INTERNAL_CALLER made for
INTERNAL_URL, the same check the scheduler's own call passes (app/internal_auth.py). Cloud Tasks
tries a failed one again (the queue's retry settings, MLModel infra), and refuses a second task of
the same name, so a dispatch run twice in a minute queues each patient once.

Called through Cloud Tasks' REST API with the service's own Google credentials, so there's no
client library to install.
"""
import logging
from functools import lru_cache

from app.config import settings

logger = logging.getLogger("mednova.scoring")

API = "https://cloudtasks.googleapis.com/v2"
# How long a task's call may take before Cloud Tasks counts it failed: the engine's 120 s, and some.
DISPATCH_DEADLINE = "150s"


class TaskError(RuntimeError):
    pass


@lru_cache
def _session():
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return AuthorizedSession(credentials)


def enqueue(name: str, path: str, session=None) -> bool:
    """Queue a POST to INTERNAL_URL + path, named name. False if a task of that name was queued already."""
    queue = settings.scoring_queue
    body = {"task": {
        "name": f"{queue}/tasks/{name}",
        "dispatchDeadline": DISPATCH_DEADLINE,
        "httpRequest": {
            "httpMethod": "POST",
            "url": settings.internal_url.rstrip("/") + path,
            "oidcToken": {"serviceAccountEmail": settings.internal_caller, "audience": settings.internal_url},
        },
    }}
    response = (session or _session()).post(f"{API}/{queue}/tasks", json=body, timeout=10)
    if response.status_code == 409:                  # ALREADY_EXISTS: queued this minute already
        return False
    if response.status_code != 200:
        raise TaskError(f"Cloud Tasks answered {response.status_code}: {response.text[:300]}")
    return True
