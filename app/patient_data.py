"""What the patient app is sent, in the shapes it reads. Shared by the patient
app's calls and the /dev page, so both always agree."""
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import (
    Appointment,
    Enrollment,
    LabResult,
    Message,
    PatientRequest,
    as_utc,
    utc_now,
)
from app.schemas import LabOut, MessageOut, RequestOut

# How the watch records when the care team hasn't changed it. The same as the
# app's defaults (WatchConfig.java), which match the training data.
DEFAULT_WATCH_SETTINGS = {
    "rate_hz": 100,
    "chunk_minutes": 10,
    "from": "06:00",
    "to": "23:00",
    "wrist": "most_affected",
}
SYNC_INTERVAL_MINUTES = 60


def public_id(prefix: str, number: int) -> str:
    """The id the app sees: apt_31, msg_121, lab_14, req_88."""
    return f"{prefix}_{number}"


def parse_public_id(prefix: str, value: str | None) -> int | None:
    """apt_31 -> 31, or None when it isn't one of ours."""
    if not value or not value.startswith(prefix + "_"):
        return None
    number = value[len(prefix) + 1:]
    return int(number) if number.isdigit() else None


def iso(moment) -> str:
    """UTC time as the rest of the API writes it: 2026-11-20T15:30:00Z"""
    return as_utc(moment).isoformat().replace("+00:00", "Z")


def appointment_view(appointment: Appointment) -> dict:
    return {
        "id": public_id("apt", appointment.id),
        "start": iso(appointment.start),
        "end": iso(appointment.end),
        "type": appointment.type,
        "with": appointment.with_whom,
        "location": appointment.location,
        "video_url": appointment.video_url,
        "status": appointment.status,
    }


def care_team_for(enrollment: Enrollment) -> list[dict]:
    """The care team the app shows: the patient's own entry (their doctor, set at registration or on the
    /dev page), with the clinic's name, phone and hours from the settings where the entry has none. Empty
    when there is nothing to show."""
    own = dict((enrollment.care_team or [{}])[0] or {})
    clinic = {"hospital": settings.clinic_name, "clinic_phone": settings.clinic_phone, "hours": settings.clinic_hours}
    team = {key: own.get(key) or clinic.get(key) for key in ("doctor", "hospital", "clinic_phone", "hours")}
    team = {key: value for key, value in team.items() if value}
    return [team] if team else []


def message_view(message: Message) -> MessageOut:
    return MessageOut(
        id=public_id("msg", message.id),
        type=message.type,
        created_at=as_utc(message.created_at),
        title=message.title,
        body=message.body,
        action=message.action,
        sender=message.sender or "care_team",
        client_id=message.client_id,
    )


def lab_view(lab: LabResult) -> LabOut:
    return LabOut(
        id=public_id("lab", lab.id),
        test_name=lab.test_name,
        value=lab.value,
        unit=lab.unit,
        reference_range=lab.reference_range,
        flag=lab.flag,
        collected_on=lab.collected_on,
        note=lab.note,
        has_file=lab.file is not None,
    )


def request_view(request: PatientRequest) -> RequestOut:
    return RequestOut(
        request_id=public_id("req", request.id),
        type=request.type,
        status=request.status,
        created_at=as_utc(request.created_at),
        updated_at=as_utc(request.updated_at),
        appointment_id=public_id("apt", request.appointment_id) if request.appointment_id else None,
        note=request.note,
    )


def appointments_for(db: Session, patient_id: UUID) -> list[dict]:
    rows = db.scalars(
        select(Appointment).where(Appointment.patient_id == patient_id).order_by(Appointment.start)
    )
    return [appointment_view(row) for row in rows]


def care_plan_settings(enrollment: Enrollment) -> dict:
    """The care plan's settings. checkin_time None lets the pack's own time apply."""
    settings = {"checkin_time": None, "sync_interval_minutes": SYNC_INTERVAL_MINUTES}
    if "parkinsons" in enrollment.patient.conditions:
        settings["watch"] = {**DEFAULT_WATCH_SETTINGS, **(enrollment.watch_settings or {})}
    return settings


def add_message(
    db: Session,
    patient_id: UUID,
    type: str,
    title: str,
    body: str,
    action: dict | None = None,
) -> Message:
    """Leave a message for the patient. The phone picks it up at its next sync."""
    message = Message(patient_id=patient_id, type=type, title=title, body=body, action=action)
    db.add(message)
    return message


def end_monitoring(enrollment: Enrollment, reason: str) -> None:
    """Stop monitoring. Every later call from the phone answers 403 "Monitoring
    for this account has ended", and the app then deletes what it holds."""
    enrollment.status = "ended"
    enrollment.ended_at = utc_now()
    enrollment.end_reason = reason
    enrollment.push_token = None
    enrollment.push_token_updated_at = None


def stored_client_ids(db: Session, model, patient_id: UUID, client_ids) -> set[str]:
    """Which of these client ids this patient has already sent, for this kind of item."""
    client_ids = {client_id for client_id in client_ids if client_id}
    if not client_ids:
        return set()
    return set(
        db.scalars(
            select(model.client_id).where(model.patient_id == patient_id, model.client_id.in_(client_ids))
        )
    )
