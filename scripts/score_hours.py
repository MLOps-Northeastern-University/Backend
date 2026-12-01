"""The hourly backstop: score every Parkinson's patient's ended hours that have no final score yet,
through the inference engine (app/scoring/engine_scores.py). The once-a-minute dispatch scores them
at each patient's pace (app/scoring/pace.py); this catches any hour it missed, such as while the
queue or the engine was down. Run hourly (Cloud Scheduler, at :20), or by hand.

Usage:
    python -m scripts.score_hours

It fails if ENGINE_URL isn't set or the engine couldn't score a patient, so the job's alert says
so. A patient whose record lacks what the model needs (the affected side) is skipped and listed.
"""
import logging
import sys
from datetime import UTC, datetime

from app.config import settings
from app.db import SessionLocal
from app.engine import EngineClient, EngineError
from app.scoring.engine_scores import score_all

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> int:
    if not settings.engine_url:
        print("Not scoring: ENGINE_URL isn't set (the inference engine's address).", file=sys.stderr)
        return 1
    try:
        with SessionLocal() as db:
            summary = score_all(db, EngineClient(settings.engine_url), datetime.now(UTC))
    except EngineError as exc:
        print(f"Not scoring: {exc}", file=sys.stderr)
        return 1
    print(f"Done with {summary['model_id']}: {summary['hours']} hours for {summary['patients']} patients.")
    for patient_id, why in summary["skipped"].items():
        print(f"  skipped {patient_id}: {why}")
    for patient_id, why in summary["failed"].items():
        print(f"  FAILED {patient_id}: {why}", file=sys.stderr)
    return 1 if summary["failed"] else 0


sys.exit(main())
