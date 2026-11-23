"""Each patient's single most important flag, for the care portal's list (GET /v1/staff/patients).

The Backend sends only a kind and a number; the portal chooses the words and colour
(Careportal src/features/patients/model/flags.ts). The numbers come from the same 14-day summary
as the patient's page (app/routers/staff_live.py compute_summary), compared with the patient's
alert thresholds (app/clinic.py).

Kinds, most urgent first:

    needs review   fall_reported        an open fall alert from a check-in
                   off_time_increase    OFF hours a day above the patient's first week (hours)
                   dyskinesia_time      dyskinesia hours a day (no model gives this yet)
                   doses_not_logged     share of scheduled doses not logged (0 to 1)
    data issue     not_synced           days since the phone last sent anything
                   low_wear_time        share of waking hours the watch was worn (0 to 1)
    stable         stable               none of the above

A patient who isn't being monitored (pending or ended) has no flag.
"""
from datetime import timedelta
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.clinic import AlertThresholds, thresholds_for
from app.models import Alert, Patient, as_utc, utc_now

FlagKind = Literal[
    "fall_reported",
    "off_time_increase",
    "dyskinesia_time",
    "doses_not_logged",
    "not_synced",
    "low_wear_time",
    "stable",
]
FlagGroup = Literal["needs_review", "data_issue"]

NEEDS_REVIEW = {"fall_reported", "off_time_increase", "dyskinesia_time", "doses_not_logged"}
DATA_ISSUE = {"not_synced", "low_wear_time"}
# No data for this long counts as not synced
NOT_SYNCED_AFTER = timedelta(days=2)


class PatientFlag(BaseModel):
    kind: FlagKind
    value: float | None = None


def group_of(flag: PatientFlag | None) -> str | None:
    if flag is None:
        return None
    if flag.kind in NEEDS_REVIEW:
        return "needs_review"
    if flag.kind in DATA_ISSUE:
        return "data_issue"
    return "stable"


def urgency(flag: PatientFlag | None) -> int:
    """For sorting: needs review, then data issues, then stable, then patients not monitored."""
    return {"needs_review": 0, "data_issue": 1, "stable": 2}.get(group_of(flag), 3)


def flag_for(db: Session, patient: Patient) -> PatientFlag | None:
    """The patient's most important flag right now, or None when they aren't being monitored."""
    enrollment = patient.enrollment
    if enrollment is None or enrollment.status != "active":
        return None
    # Here, not at the top: staff_live imports the routers' shared helpers
    from app.routers.staff_live import compute_summary

    thresholds: AlertThresholds = thresholds_for(db, enrollment)[0]
    summary = compute_summary(db, patient)

    fall = db.scalar(
        select(Alert.id).where(
            Alert.patient_id == patient.id, Alert.status == "open", Alert.rule_id == "FALL_REPORTED"
        ).limit(1)
    )
    if fall is not None:
        return PatientFlag(kind="fall_reported")

    if summary.off_hours_per_day is not None and summary.off_hours_baseline is not None:
        increase = round(summary.off_hours_per_day - summary.off_hours_baseline, 1)
        if increase >= thresholds.off_hours_increase:
            return PatientFlag(kind="off_time_increase", value=increase)

    if summary.dyskinesia_hours_per_day is not None and summary.dyskinesia_hours_per_day >= thresholds.dyskinesia_hours:
        return PatientFlag(kind="dyskinesia_time", value=round(summary.dyskinesia_hours_per_day, 1))

    if summary.dose_adherence is not None:
        missed = round(1 - summary.dose_adherence, 2)
        if missed >= thresholds.missed_dose_share:
            return PatientFlag(kind="doses_not_logged", value=missed)

    now = utc_now()
    last = summary.last_synced_at or as_utc(enrollment.enrolled_at)
    if last is not None and now - last >= NOT_SYNCED_AFTER:
        return PatientFlag(kind="not_synced", value=(now - last).days)

    if "parkinsons" in patient.conditions and summary.wear_time is not None and summary.wear_time < thresholds.low_wear_share:
        return PatientFlag(kind="low_wear_time", value=round(summary.wear_time, 2))

    return PatientFlag(kind="stable")
