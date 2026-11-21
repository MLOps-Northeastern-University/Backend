"""The nightly prediction-drift check: is the released model saying OFF unlike it did in training?

Each night (a UTC day), the P(OFF) the server gave every Parkinson's patient's worn hours is
compared with how often the model said each P(OFF) band on its own training hours: the bundle's
stats.json prediction_reference (the model pipeline's export writes it). The comparison is the
population stability index (PSI, model_metrics.psi): about 0 for the same spread, over 0.25 a big
shift. It's stored with the night's other model metrics, as psi_p_off.

Prediction drift works for any model family, whatever its inputs: every model gives P(OFF).

The rule that asks for a retrain, kept simple on purpose:

    psi_p_off over PSI_LIMIT, MIN_NIGHTS nights in a row, each with MIN_PATIENTS patients and
    MIN_DRIFT_VALUES hours

Then a report goes to settings.drift_reports (<model>-<night>.json), once. MLModel's drift
workflow turns it into a GitHub issue: close it within 24 hours to reject the retrain; if it's
still open, the workflow starts the retrain (at most one a week). The Backend holds no GitHub
credential: it only writes the report.
"""

import json
import logging
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import settings
from app.model_metrics import MIN_DRIFT_VALUES, MIN_PATIENTS, psi
from app.models import ModelMetric, Prediction

logger = logging.getLogger("mednova.scoring")

METRIC = "psi_p_off"
PSI_LIMIT = 0.25
MIN_NIGHTS = 3


def reference_stats(stats: dict) -> dict | None:
    """The bundle's P(OFF) reference as model_metrics.psi takes it: the inner band edges and each
    band's share of the training hours. None when the bundle has none (a release from before it)."""
    reference = (stats or {}).get("prediction_reference")
    if not reference or not sum(reference.get("counts", [])):
        return None
    counts = np.array(reference["counts"], dtype=float)
    return {"edges": reference["bands"][1:-1], "shares": (counts / counts.sum()).tolist()}


def night_p_off(db: Session, model_id: str, night: date) -> tuple[np.ndarray, int]:
    """The server's P(OFF) for every worn hour of the night, and how many patients they're from."""
    start = datetime.combine(night, time(), UTC)
    rows = db.scalars(
        select(Prediction).where(Prediction.source == "server", Prediction.model_id == model_id,
                                 Prediction.hour_start >= start, Prediction.hour_start < start + timedelta(days=1))
    ).all()
    worn = [p for p in rows if isinstance(p.output, dict) and p.output.get("p_off") is not None]
    return np.array([p.output["p_off"] for p in worn], dtype=float), len({p.patient_id for p in worn})


def check_night(db: Session, released, night: date) -> ModelMetric | None:
    """Work out and store the night's psi_p_off for the released model (replacing an earlier one)."""
    reference = reference_stats(released.stats)
    if reference is None:
        logger.warning("%s's stats.json has no prediction_reference: drift isn't checked", released.model_id)
        return None
    values, patients = night_p_off(db, released.model_id, night)
    enough = len(values) >= MIN_DRIFT_VALUES and patients >= MIN_PATIENTS
    metric = ModelMetric(night=night, model_id=released.model_id, name=METRIC, slice="all",
                         value=psi(reference, values) if enough else None, count=len(values),
                         details={"patients": patients, "limit": PSI_LIMIT})
    db.execute(delete(ModelMetric).where(ModelMetric.night == night, ModelMetric.model_id == released.model_id,
                                         ModelMetric.name == METRIC))
    db.add(metric)
    db.commit()
    return metric


def drift_nights(db: Session, model_id: str, night: date) -> list[ModelMetric] | None:
    """The last MIN_NIGHTS nights' psi_p_off up to night, if every one of them is over the limit."""
    nights = [night - timedelta(days=i) for i in range(MIN_NIGHTS)]
    found = {m.night: m for m in db.scalars(
        select(ModelMetric).where(ModelMetric.model_id == model_id, ModelMetric.name == METRIC,
                                  ModelMetric.night.in_(nights)))}
    rows = [found.get(n) for n in nights]
    if all(m is not None and m.value is not None and m.value > PSI_LIMIT for m in rows):
        return rows
    return None


def write_report(released, night: date, nights: list[ModelMetric]) -> str:
    """The report asking for a retrain, for MLModel's drift workflow. Returns where it went."""
    report = {
        "model_id": released.model_id,
        "version": released.version,
        "candidate": released.candidate,
        "night": night.isoformat(),
        "rule": f"{METRIC} over {PSI_LIMIT} for {MIN_NIGHTS} nights in a row, each with {MIN_PATIENTS}+ patients "
                f"and {MIN_DRIFT_VALUES}+ hours",
        "nights": [{"night": m.night.isoformat(), "psi": round(m.value, 4), "hours": m.count,
                    "patients": (m.details or {}).get("patients")} for m in sorted(nights, key=lambda m: m.night)],
        "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    location = f"{settings.drift_reports.rstrip('/')}/{released.model_id}-{night.isoformat()}.json"
    text = json.dumps(report, indent=2)
    if location.startswith("gs://"):
        from google.cloud import storage

        bucket, _, path = location.removeprefix("gs://").partition("/")
        storage.Client().bucket(bucket).blob(path).upload_from_string(text, content_type="application/json")
    else:
        from pathlib import Path

        Path(location).parent.mkdir(parents=True, exist_ok=True)
        Path(location).write_text(text, encoding="utf-8")
    return location


def check(db: Session, released, night: date) -> dict:
    """The whole nightly check: the night's psi_p_off, and the report if the rule now holds."""
    metric = check_night(db, released, night)
    nights = drift_nights(db, released.model_id, night) if metric is not None else None
    report = write_report(released, night, nights) if nights else None
    return {"psi": None if metric is None else metric.value, "hours": 0 if metric is None else metric.count,
            "report": report}
