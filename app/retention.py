"""When monitoring ends, and when the patient's monitoring data is deleted.

Monitoring ends in one of three ways: the patient stops sharing in the app, the care team ends it in
the portal, or the monitoring window (monitoring_days from enrollment) runs out, which
scripts/end_and_purge.py checks every night.

ARCHIVE_AFTER_DAYS (1) after it ends, the same script archives the patient: out of the care
portal's lists and notifications, every record kept, restorable. A patient restored after that isn't
archived again for the same ending. Staff can also archive (and doctors delete) by hand.

DATA_RETENTION_DAYS after it ends, the same script deletes everything the phone sent and everything
sent to the phone: watch data, wrist hours, readings, check-ins, doses, model results, messages,
requests, appointments, labs and alerts. What stays is the care team's own clinical record: the
patient's details as registered, their prescriptions, visits and signed notes. Model metrics hold
no patient IDs, so they stay too. The app deletes its own copy as soon as monitoring ends.
"""
from datetime import timedelta

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import (
    Alert,
    Appointment,
    ClinicianNote,
    DoseEvent,
    Enrollment,
    LabResult,
    Message,
    ModelStatus,
    NoteAddendum,
    Patient,
    PatientRequest,
    Prediction,
    Prescription,
    ProfileChange,
    QuestionnaireResponse,
    Reading,
    Recording,
    StaffThreadRead,
    Visit,
    WatchChunk,
    WristHour,
    as_utc,
    utc_now,
)
from app.patient_data import end_monitoring

# Deleted in this order: a request points at its appointment, a dose at its prescription
MONITORING_TABLES = [
    WatchChunk,
    WristHour,
    Reading,
    Prediction,
    QuestionnaireResponse,
    DoseEvent,
    Recording,
    ModelStatus,
    ProfileChange,
    Message,
    PatientRequest,
    Appointment,
    LabResult,
    Alert,
    StaffThreadRead,
]


def end_now(enrollment: Enrollment, reason: str, note: str | None = None) -> str | None:
    """End monitoring now. Returns the push token the phone had, so the caller can push
    enrollment_ended after committing (ending clears the token from the enrollment)."""
    token = enrollment.push_token
    end_monitoring(enrollment, reason)
    enrollment.end_note = note
    return token


def window_ended(db: Session) -> list[tuple[Enrollment, str | None]]:
    """End every active enrollment whose monitoring days have run out. The caller commits, then
    pushes enrollment_ended to each returned token."""
    now = utc_now()
    ended = []
    for enrollment in db.scalars(select(Enrollment).where(Enrollment.status == "active")):
        enrolled = as_utc(enrollment.enrolled_at)
        if enrolled is not None and enrolled + timedelta(days=enrollment.monitoring_days) <= now:
            ended.append((enrollment, end_now(enrollment, "window_ended")))
    return ended


def purge_patient(db: Session, patient: Patient) -> dict[str, int]:
    """Delete the patient's monitoring data (the tables above) and unlink their app account.
    Returns how many rows went from each table. The caller commits."""
    counts = {}
    for table in MONITORING_TABLES:
        result = db.execute(delete(table).where(table.patient_id == patient.id))
        counts[table.__tablename__] = result.rowcount or 0
    # What the patient typed in the app
    patient.preferred_name = None
    patient.email = None
    enrollment = patient.enrollment
    if enrollment is not None:
        enrollment.firebase_uid = None
        enrollment.push_token = None
        enrollment.code_hash = None
        enrollment.purged_at = utc_now()
    return counts


AUTO = "auto"           # archived_by when the nightly job archived the patient


def archive_ended(db: Session) -> list[Patient]:
    """Archive every patient whose monitoring ended ARCHIVE_AFTER_DAYS ago or more, unless already
    archived or restored since it ended. Returns them. The caller commits."""
    now = utc_now()
    cutoff = now - timedelta(days=settings.archive_after_days)
    patients = list(
        db.scalars(
            select(Patient)
            .join(Patient.enrollment)
            .where(
                Enrollment.status == "ended",
                Enrollment.ended_at <= cutoff,
                Patient.archived_at.is_(None),
                or_(Patient.restored_at.is_(None), Patient.restored_at < Enrollment.ended_at),
            )
        )
    )
    for patient in patients:
        patient.archived_at = now
        patient.archived_by = AUTO
    return patients


def delete_for_good(db: Session, patient: Patient) -> dict[str, int]:
    """Delete everything about the patient: the monitoring data (purge_patient's tables), then the
    clinical record (notes and their addenda, visits, prescriptions), the enrollment and the patient.
    Returns how many rows went from each table. The caller deletes the stored watch copies and the
    engine's hours, and commits. The audit log keeps its entries (IDs only, no foreign key)."""
    counts = purge_patient(db, patient)
    patient_id = patient.id
    notes = select(ClinicianNote.id).where(ClinicianNote.patient_id == patient_id)
    for table, where in (
        (NoteAddendum, NoteAddendum.note_id.in_(notes)),
        (ClinicianNote, ClinicianNote.patient_id == patient_id),
        (Visit, Visit.patient_id == patient_id),
        (Prescription, Prescription.patient_id == patient_id),
        (Enrollment, Enrollment.patient_id == patient_id),
    ):
        result = db.execute(delete(table).where(where))
        counts[table.__tablename__] = result.rowcount or 0
    db.flush()
    db.expunge_all()
    result = db.execute(delete(Patient).where(Patient.id == patient_id))
    counts[Patient.__tablename__] = result.rowcount or 0
    return counts


def due_for_purge(db: Session) -> list[Patient]:
    """Patients whose monitoring ended more than DATA_RETENTION_DAYS ago and whose data is still here."""
    cutoff = utc_now() - timedelta(days=settings.data_retention_days)
    return list(
        db.scalars(
            select(Patient)
            .join(Patient.enrollment)
            .where(
                Enrollment.status == "ended",
                Enrollment.purged_at.is_(None),
                Enrollment.ended_at <= cutoff,
            )
        )
    )
