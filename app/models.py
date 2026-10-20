import uuid
from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utc_now():
    return datetime.now(UTC)


def as_utc(moment: datetime | None) -> datetime | None:
    """Make sure a time from the database carries the UTC time zone."""
    if moment is not None and moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment


class Patient(Base):
    """Who the patient is. Health information, never used for login."""

    __tablename__ = "patients"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    full_name: Mapped[str] = mapped_column(String(200))
    phone: Mapped[str] = mapped_column(String(30))
    # Age when enrolled, and sex. Both are model inputs, so they are required.
    age: Mapped[int] = mapped_column()
    sex: Mapped[str] = mapped_column(String(10))
    conditions: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    # Firebase ID of the staff member who created this patient (empty for test scripts)
    created_by: Mapped[str | None] = mapped_column(String(128))

    enrollment: Mapped["Enrollment"] = relationship(back_populates="patient")


class Enrollment(Base):
    """How the patient connects to MedNova. Login information only."""

    __tablename__ = "enrollments"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), unique=True)

    # pending: waiting for the patient to enter the code
    # active:  linked to a Firebase account
    # ended:   monitoring finished or sharing stopped
    status: Mapped[str] = mapped_column(String(20), default="pending")

    # One-time code from the discharge sheet, stored only in scrambled form
    code_hash: Mapped[str | None] = mapped_column(String(64), unique=True)
    code_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # The patient's Firebase account (Google, email, or any other sign-in)
    firebase_uid: Mapped[str | None] = mapped_column(String(128), unique=True)
    enrolled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # The phone's address for push notifications (Firebase Cloud Messaging)
    push_token: Mapped[str | None] = mapped_column(String(4096))
    push_token_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    monitoring_days: Mapped[int] = mapped_column(default=30)

    patient: Mapped[Patient] = relationship(back_populates="enrollment")


class Recording(Base):
    """One movement task recorded by the watch, e.g. finger to nose.

    The raw accelerometer samples are kept in one JSON column: a 15-second
    task at 50 Hz is 750 samples, small enough for one row.
    """

    __tablename__ = "recordings"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    device: Mapped[str] = mapped_column(String(30))
    wrist: Mapped[str] = mapped_column(String(10))
    side: Mapped[str] = mapped_column(String(20))
    task: Mapped[str] = mapped_column(String(60))
    task_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    task_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    sampling_rate_hz: Mapped[int] = mapped_column()

    # [{"t": 1760900000.0, "x": 0.12, "y": -9.71, "z": 1.03}, ...]
    samples: Mapped[list[dict]] = mapped_column(JSON)

    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class QuestionnaireResponse(Base):
    """One set of answers to a condition pack's daily questions."""

    __tablename__ = "responses"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    # Which pack the questions came from, so answers stay readable if the pack changes
    condition: Mapped[str] = mapped_column(String(40))
    pack_version: Mapped[int] = mapped_column()

    # {"tremor": 2, "fall": false, ...}, keyed by the question ids in the pack
    answers: Mapped[dict] = mapped_column(JSON)

    answered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Prescription(Base):
    """One medicine on a patient's prescription. A new prescription ends the
    current rows (ended_at) and adds new ones, so the history is kept."""

    __tablename__ = "prescriptions"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    name: Mapped[str] = mapped_column(String(200))
    dose: Mapped[str] = mapped_column(String(100))
    # Times of day to take it, in the patient's local time: ["08:00", "20:00"]
    times: Mapped[list[str]] = mapped_column(JSON)

    # Firebase ID of the staff member who prescribed it
    prescribed_by: Mapped[str] = mapped_column(String(128))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DoseEvent(Base):
    """The patient took one dose of a medicine. Name and dose come from the
    prescription row, so the patient only reports which medicine and when."""

    __tablename__ = "dose_events"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    medicine_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("prescriptions.id"), index=True)

    taken_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
