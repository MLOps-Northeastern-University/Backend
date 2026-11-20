"""Score the hours not scored yet: every Parkinson's patient's, with the released model.

An hour is scored once it has ended (plus settings.scoring_grace_minutes, for its last chunks) and
has watch data, for each model version: a new release scores the hours again, as its own
predictions. Each hour is scored with the settings.scoring_history_days before it, since the
patient baseline compares the patient with their own last 7 days, so one dataset covers the hours
to score and that history, and only the hours to score are stored.

    python -m scripts.score_hours        # hourly, by Cloud Scheduler; or by hand
"""

import logging
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Enrollment, Patient, Prediction, WristHour, as_utc
from app.scoring.inputs import InputsMissing, Span, dataset_for
from app.scoring.outputs import server_output

logger = logging.getLogger("mednova.scoring")

PACK = "parkinsons"


def floor_hour(when: datetime) -> datetime:
    return as_utc(when).replace(minute=0, second=0, microsecond=0)


def hours_to_score(db: Session, patient: Patient, model_id: str, now: datetime) -> list[datetime]:
    """The ended hours with watch data, within the lookback, that this model hasn't scored yet."""
    last = floor_hour(now - timedelta(minutes=settings.scoring_grace_minutes))   # this hour hasn't ended
    first = last - timedelta(hours=settings.scoring_lookback_hours)
    with_data = db.scalars(
        select(WristHour.hour_start)
        .where(WristHour.patient_id == patient.id, WristHour.hour_start >= first, WristHour.hour_start < last)
    ).all()
    scored = set(db.scalars(
        select(Prediction.hour_start)
        .where(Prediction.patient_id == patient.id, Prediction.source == "server", Prediction.model_id == model_id,
               Prediction.hour_start >= first)
    ).all())
    scored = {as_utc(h) for h in scored}
    return sorted(as_utc(h) for h in with_data if as_utc(h) not in scored)


def score_patient(db: Session, patient: Patient, released, now: datetime) -> int:
    """Score and store the patient's hours not scored yet. Returns how many hours it stored."""
    todo = hours_to_score(db, patient, released.model_id, now)
    if not todo:
        return 0
    start = todo[0] - timedelta(days=settings.scoring_history_days)
    span = Span(start=start, hours=int((todo[-1] - start).total_seconds() // 3600) + 1)
    dataset = dataset_for(released, db, patient, span)
    predictions = released.model.predict(dataset)

    worn_hours = _worn_hours(dataset, str(patient.id))
    for hour in todo:
        index = int((hour - span.start).total_seconds() // 3600)
        probs = ({label: [round(float(p), 6) for p in values[index]] for label, values in predictions.probs.items()}
                 if index in worn_hours else None)
        db.add(Prediction(
            patient_id=patient.id,
            client_id=f"server-{released.model_id}-{hour:%Y%m%dT%H}",
            model_id=released.model_id,
            pack_id=PACK,
            made_at=now,
            hour_start=hour,
            source="server",
            output=server_output(probs),
            payload={"model_version": released.version, "candidate": released.candidate,
                     "inputs": sorted(released.needs), "history_from": span.start.isoformat()},
        ))
    db.commit()
    return len(todo)


def _worn_hours(dataset, pid: str) -> set[int]:
    """The dataset's hours with at least one worn window (every hour, for a model without windows)."""
    if dataset.windows is None:
        return set(range(len(dataset.hours)))
    windows = dataset.windows[pid]
    return set(np.unique(windows.time_s[windows.worn] // 3600).astype(int).tolist())


def parkinsons_patients(db: Session) -> list[Patient]:
    """Every enrolled patient whose plan is Parkinson's."""
    patients = db.scalars(
        select(Patient).join(Enrollment, Enrollment.patient_id == Patient.id).where(Enrollment.status == "active")
    ).all()
    return [p for p in patients if PACK in (p.conditions or [])]


def score_all(db: Session, released, now: datetime) -> dict:
    """Score every Parkinson's patient's new hours. {patients, hours, skipped: {patient: why}}."""
    summary = {"patients": 0, "hours": 0, "skipped": {}}
    for patient in parkinsons_patients(db):
        try:
            stored = score_patient(db, patient, released, now)
        except InputsMissing as exc:
            summary["skipped"][str(patient.id)] = str(exc)
            logger.warning("not scoring %s: %s", patient.id, exc)
            continue
        summary["patients"] += bool(stored)
        summary["hours"] += stored
    return summary
