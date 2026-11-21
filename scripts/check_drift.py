"""The nightly prediction-drift check (app/scoring/drift.py), for the released model: the night's
psi_p_off, stored with the model metrics, and a report asking for a retrain when the rule holds.

Usage:
    python -m scripts.check_drift              # last night (yesterday, UTC)
    python -m scripts.check_drift 2026-11-17
"""
import logging
import sys
from datetime import UTC, date, datetime, timedelta

from app.db import SessionLocal
from app.scoring import drift
from app.scoring.bundle import BundleError, active_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
night = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime.now(UTC).date() - timedelta(days=1)

try:
    released = active_model()
except BundleError as exc:
    print(f"Not checking: {exc}", file=sys.stderr)
    sys.exit(1)

with SessionLocal() as db:
    result = drift.check(db, released, night)
psi = "not enough hours" if result["psi"] is None else f"{result['psi']:.3f}"
print(f"{night} {released.model_id}: psi_p_off {psi} over {result['hours']} hours")
if result["report"]:
    print(f"Drift: retrain asked for, report at {result['report']}")
