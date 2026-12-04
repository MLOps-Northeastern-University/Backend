"""Calls from Google's schedulers and queues, never from people: the scoring pace (app/scoring/pace.py).

    POST /internal/scoring/dispatch              Cloud Scheduler, once a minute: queue the patients due
    POST /internal/scoring/patients/{id}         Cloud Tasks, one per patient due: score them now
    POST /internal/alerts                        Pub/Sub push: a Cloud Monitoring incident or a CI alert

All need a Google ID token for INTERNAL_CALLER (app/internal_auth.py). Hidden from the API's docs.
"""
import logging
from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app import system_alerts
from app.cloud_tasks import TaskError, enqueue
from app.config import settings
from app.db import get_db
from app.engine import EngineError, EngineRefused, engine_client
from app.internal_auth import internal_caller
from app.models import Patient, utc_now
from app.scoring.engine_scores import PACK, score_patient
from app.scoring.pace import due_patients, minute_of

logger = logging.getLogger("mednova.scoring")

router = APIRouter(prefix="/internal", include_in_schema=False, dependencies=[Depends(internal_caller)])


def _engine():
    engine = engine_client()
    if engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No engine to score with (ENGINE_URL).")
    return engine


def _score(db: Session, patient: Patient, engine, now) -> dict:
    """Score one patient's hours to score, with the hour so far. Raises EngineError if the engine can't."""
    try:
        served = engine.model()
        stored = score_patient(db, patient, engine, served["model_id"], now, so_far=True,
                               needs=tuple(served.get("needs") or ()))
    except EngineRefused as exc:
        db.rollback()
        logger.warning("not scoring %s: %s", patient.id, exc)
        return {"hours": 0, "skipped": str(exc)}
    return {"hours": stored}


@router.post("/scoring/dispatch")
def dispatch(db: Session = Depends(get_db)):
    """Queue a scoring task for each patient due this minute; without SCORING_QUEUE, score them here."""
    if engine_client() is None:
        return {"due": 0, "note": "no engine (ENGINE_URL)"}
    now = utc_now()
    minute = minute_of(now)
    due = due_patients(db, now)
    if settings.scoring_queue:
        queued, failed = 0, 0
        for patient in due:
            try:
                queued += enqueue(f"score-{patient.id}-{minute}", f"/internal/scoring/patients/{patient.id}")
            except TaskError as exc:
                failed += 1
                logger.warning("couldn't queue scoring for %s: %s", patient.id, exc)
        if failed and not queued:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Cloud Tasks refused every task.")
        return {"due": len(due), "queued": queued, "failed": failed}
    engine, hours, failed = _engine(), 0, 0
    for patient in due:
        try:
            hours += _score(db, patient, engine, now)["hours"]
        except EngineError:
            db.rollback()
            failed += 1
    return {"due": len(due), "hours": hours, "failed": failed}


@router.post("/scoring/patients/{patient_id}")
def score_one(patient_id: UUID, db: Session = Depends(get_db)):
    """Score one patient now. A 503 when the engine can't, so Cloud Tasks tries again."""
    patient = db.get(Patient, patient_id)
    enrollment = patient.enrollment if patient is not None else None
    if enrollment is None or enrollment.status != "active" or PACK not in (patient.conditions or []):
        return {"hours": 0, "skipped": "not a monitored Parkinson's patient"}
    try:
        return _score(db, patient, _engine(), utc_now())
    except EngineError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"The engine couldn't score: {exc}") from None


@router.post("/alerts")
def receive_alert(envelope: dict = Body(...), db: Session = Depends(get_db)):
    """A system alert from the ops-alerts topic (app/system_alerts.py). A message it can't read is
    acknowledged (200) and logged, so Pub/Sub doesn't push it again forever."""
    try:
        alert = system_alerts.from_pubsub(db, envelope)
    except system_alerts.AlertMessageError as exc:
        db.rollback()
        logger.warning("dropped an alert message: %s", exc)
        return {"stored": False, "reason": str(exc)}
    db.commit()
    return {"stored": True, "key": alert.key, "state": alert.state}
