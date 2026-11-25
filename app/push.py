"""Push notifications to the patient app (Firebase Cloud Messaging).

A push is a data message with one field, its type, and nothing else: no name, no health data, no
message text. The app reads the type and syncs the matching part with its own sign-in
(AndroidApp: PushHandler.java). Pushes can be late or lost; the app's hourly sync covers that, so
a push that fails here is logged and dropped, never retried and never an error for the caller.

The types are the ones the app knows (AndroidApp core/api/Push.java), listed in PushType.
"""
import logging
from typing import Literal
from uuid import UUID

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Enrollment

log = logging.getLogger("uvicorn.error")

PushType = Literal[
    "care_plan_changed",  # medicines, care team, appointments, monitoring days, watch settings
    "new_message",  # a message from the care team, or an answer to a request
    "checkin_requested",  # the care team asks for a check-in now
    "model_available",  # a new phone model to download (a rollout or a rollback)
    "lab_added",  # a new lab result
    "enrollment_ended",  # monitoring ended; the app checks with the API, then deletes its data
]


def deliver(token: str, push_type: str) -> None:
    """Send one data message. Raises what Firebase raises; notify() handles it."""
    from firebase_admin import messaging

    from app.firebase import init_firebase

    init_firebase()
    messaging.send(
        messaging.Message(
            data={"type": push_type},
            token=token,
            android=messaging.AndroidConfig(priority="high", ttl=24 * 3600),
        )
    )


def notify(db: Session, patient_id: UUID, push_type: PushType, even_if_ended: bool = False) -> bool:
    """Tell the patient's phone that something changed. Call it after the change is committed.
    True when a push went out. Nothing is sent with PUSH_ENABLED off, without a push token, or
    to a phone whose monitoring has ended (except enrollment_ended itself)."""
    if not settings.push_enabled:
        return False
    enrollment = db.query(Enrollment).filter(Enrollment.patient_id == patient_id).one_or_none()
    if enrollment is None or not enrollment.push_token:
        return False
    if enrollment.status != "active" and not even_if_ended:
        return False
    try:
        deliver(enrollment.push_token, push_type)
        return True
    except Exception as error:  # noqa: BLE001  (a push must never fail the request)
        if type(error).__name__ in ("UnregisteredError", "SenderIdMismatchError"):
            # The app was uninstalled or its token replaced: forget it until the app sends a new one
            enrollment.push_token = None
            db.commit()
        log.warning("Push %s not sent: %s", push_type, type(error).__name__)
        return False


def notify_token(token: str | None, push_type: PushType) -> bool:
    """Push to a token already taken from an enrollment, for when the enrollment no longer holds it
    (ending monitoring clears the token, but the phone still needs to hear enrollment_ended)."""
    if not settings.push_enabled or not token:
        return False
    try:
        deliver(token, push_type)
        return True
    except Exception as error:  # noqa: BLE001
        log.warning("Push %s not sent: %s", push_type, type(error).__name__)
        return False
