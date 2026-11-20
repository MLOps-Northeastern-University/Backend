"""Wake the patient's phone when the care team changes something for them.

A push carries only what changed (the app's core/api/Push.java types), never health data: the phone then syncs
and fetches the details with its own sign-in. Sent through Firebase Cloud Messaging to the token the app gave
with POST /v1/me/push-token, off the request's thread, so a slow or failed push never slows or fails the call.
A token Firebase no longer knows is forgotten. Pushes can be late or lost; the phone's periodic sync covers that.
"""
import logging
from concurrent.futures import ThreadPoolExecutor

from app.config import settings

log = logging.getLogger(__name__)

CARE_PLAN_CHANGED = "care_plan_changed"   # appointments, medicines, monitoring days, request answers
NEW_MESSAGE = "new_message"
CHECKIN_REQUESTED = "checkin_requested"
LAB_ADDED = "lab_added"

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="push")


def notify(enrollment, kind: str) -> None:
    """Queue a push of this kind to the enrollment's phone, if it has given a push token."""
    if enrollment is None or not enrollment.push_token or not settings.push_enabled:
        return
    _pool.submit(deliver, str(enrollment.id), enrollment.push_token, kind)


def deliver(enrollment_id: str, token: str, kind: str) -> None:
    """Send one push. Replaced in tests, which never call Firebase."""
    from firebase_admin import messaging

    from app.firebase import init_firebase

    try:
        init_firebase()
        messaging.send(messaging.Message(
            token=token,
            data={"type": kind},
            android=messaging.AndroidConfig(priority="high", ttl=3600),
        ))
        log.info("push sent: %s", kind)
    except messaging.UnregisteredError:
        forget(enrollment_id, token)
    except Exception as error:  # noqa: BLE001 - a push is best effort; the next sync brings the same change
        log.warning("push failed: %s", type(error).__name__)


def forget(enrollment_id: str, token: str) -> None:
    """The app was removed or its token changed: stop sending to the old one."""
    from app.db import SessionLocal
    from app.models import Enrollment

    with SessionLocal() as db:
        row = db.get(Enrollment, enrollment_id)
        if row is not None and row.push_token == token:
            row.push_token = None
            db.commit()
