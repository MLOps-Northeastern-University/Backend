"""Score every Parkinson's patient's hours that ended and aren't scored yet, with the released model
(app/scoring/). Run hourly (Cloud Scheduler), or by hand.

Usage:
    python -m scripts.score_hours

With ENGINE_URL set, the inference engine scores them (app/scoring/engine_scores.py); the run
fails if the engine couldn't score a patient, so the job's alert says so. Without it, the model is
loaded here: the version the registry's active.json names (MODEL_REGISTRY, MODEL_FAMILY), fetched
once per version into SCORING_CACHE_DIR, with harnet10's weights (HARNET_DIR). Either way a patient
whose record lacks what the model needs (the affected side, DBS) is skipped and listed.
"""
import logging
import sys
from datetime import UTC, datetime

from app.config import settings
from app.db import SessionLocal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def with_engine() -> int:
    from app.engine import EngineClient, EngineError
    from app.scoring.engine_scores import score_all

    engine = EngineClient(settings.engine_url)
    try:
        with SessionLocal() as db:
            summary = score_all(db, engine, datetime.now(UTC))
    except EngineError as exc:
        print(f"Not scoring: {exc}", file=sys.stderr)
        return 1
    print(f"Done with the engine ({summary['model_id']}): {summary['hours']} hours for {summary['patients']} patients.")
    for patient_id, why in summary["skipped"].items():
        print(f"  skipped {patient_id}: {why}")
    for patient_id, why in summary["failed"].items():
        print(f"  FAILED {patient_id}: {why}", file=sys.stderr)
    return 1 if summary["failed"] else 0


def in_process() -> int:
    from app.scoring.bundle import BundleError, active_model
    from app.scoring.score import score_all

    try:
        released = active_model()
    except BundleError as exc:
        print(f"Not scoring: {exc}", file=sys.stderr)
        return 1
    print(f"Scoring with {released.model_id} ({released.candidate}; inputs: {', '.join(released.needs)})")
    with SessionLocal() as db:
        summary = score_all(db, released, datetime.now(UTC))
    print(f"Done: {summary['hours']} hours for {summary['patients']} patients.")
    for patient_id, why in summary["skipped"].items():
        print(f"  skipped {patient_id}: {why}")
    return 0


sys.exit(with_engine() if settings.engine_url else in_process())
