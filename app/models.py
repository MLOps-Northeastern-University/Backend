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
