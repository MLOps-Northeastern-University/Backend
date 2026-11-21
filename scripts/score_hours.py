"""Score every Parkinson's patient's hours that ended and aren't scored yet, with the released model
(app/scoring/). Run hourly (Cloud Scheduler), or by hand.

Usage:
    python -m scripts.score_hours

The model is the version the registry's active.json names (MODEL_REGISTRY, MODEL_FAMILY); it's
fetched once per version into SCORING_CACHE_DIR, with harnet10's weights (HARNET_DIR). A patient
whose record lacks what the model needs (the affected side, DBS) is skipped and listed.
"""
import logging
import sys
from datetime import UTC, datetime

from app.db import SessionLocal
from app.scoring.bundle import BundleError, active_model
from app.scoring.score import score_all

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

try:
    released = active_model()
except BundleError as exc:
    print(f"Not scoring: {exc}", file=sys.stderr)
    sys.exit(1)

print(f"Scoring with {released.model_id} ({released.candidate}; inputs: {', '.join(released.needs)})")
with SessionLocal() as db:
    summary = score_all(db, released, datetime.now(UTC))
print(f"Done: {summary['hours']} hours for {summary['patients']} patients.")
for patient_id, why in summary["skipped"].items():
    print(f"  skipped {patient_id}: {why}")
