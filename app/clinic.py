"""The clinic's settings and each patient's alert thresholds.

The thresholds decide when a patient is flagged in the care portal's list (app/flags.py). Every
patient follows the clinic's defaults until someone on the care team sets their own
(PUT /v1/staff/patients/{id}/care-plan); an admin changes the defaults (PUT /v1/admin/settings).
"""
from datetime import datetime

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models import ClinicSetting, Enrollment, utc_now

CLINIC_ROW = 1


class AlertThresholds(BaseModel):
    """When a patient is flagged. Hours a day, or 0 to 1 shares (Careportal's AlertThresholds)."""

    # OFF time up this many hours a day on the patient's own first week
    off_hours_increase: float = Field(ge=0.25, le=6)
    # Dyskinesia this many hours a day
    dyskinesia_hours: float = Field(ge=0.25, le=12)
    # This share of scheduled doses not logged
    missed_dose_share: float = Field(ge=0.05, le=1)
    # The watch worn for less than this share of waking hours
    low_wear_share: float = Field(ge=0.1, le=1)


DEFAULT_THRESHOLDS = AlertThresholds(
    off_hours_increase=1, dyskinesia_hours=2, missed_dose_share=0.2, low_wear_share=0.6
)
DEFAULT_CLINIC_NAME = "MedNova Clinic"
DEFAULT_MONITORING_DAYS = 30


class ClinicSettings(BaseModel):
    clinic_name: str
    default_monitoring_days: int
    default_alert_thresholds: AlertThresholds
    updated_at: datetime
    updated_by: str


class ClinicSettingsUpdate(BaseModel):
    clinic_name: str = Field(min_length=1, max_length=100)
    default_monitoring_days: int = Field(ge=1, le=90)
    default_alert_thresholds: AlertThresholds


def clinic_row(db: Session) -> ClinicSetting | None:
    return db.get(ClinicSetting, CLINIC_ROW)


def clinic_settings(db: Session) -> ClinicSettings:
    """The clinic's settings, or the defaults until an admin first saves them."""
    row = clinic_row(db)
    if row is None:
        return ClinicSettings(
            clinic_name=DEFAULT_CLINIC_NAME,
            default_monitoring_days=DEFAULT_MONITORING_DAYS,
            default_alert_thresholds=DEFAULT_THRESHOLDS,
            updated_at=datetime(2026, 1, 1).astimezone(),
            updated_by="MedNova",
        )
    return ClinicSettings(
        clinic_name=row.clinic_name,
        default_monitoring_days=row.default_monitoring_days,
        default_alert_thresholds=AlertThresholds(**row.default_alert_thresholds),
        updated_at=row.updated_at,
        updated_by=row.updated_by,
    )


def save_clinic_settings(db: Session, update: ClinicSettingsUpdate, by: str) -> ClinicSettings:
    """Replace the clinic's settings. The caller commits."""
    row = clinic_row(db) or ClinicSetting(id=CLINIC_ROW)
    row.clinic_name = update.clinic_name
    row.default_monitoring_days = update.default_monitoring_days
    row.default_alert_thresholds = update.default_alert_thresholds.model_dump()
    row.updated_by = by[:100]
    row.updated_at = utc_now()
    db.add(row)
    db.flush()
    return clinic_settings(db)


def thresholds_for(db: Session, enrollment: Enrollment | None) -> tuple[AlertThresholds, bool]:
    """The patient's thresholds, and whether they are the clinic's defaults."""
    if enrollment is not None and enrollment.alert_thresholds:
        return AlertThresholds(**enrollment.alert_thresholds), False
    return clinic_settings(db).default_alert_thresholds, True
