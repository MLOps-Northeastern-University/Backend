"""Work out one night's model metrics (a UTC day) into model_metrics. A night
worked out again replaces its rows, so it is safe to run more than once.

Usage:
    python -m scripts.compute_model_metrics              # yesterday
    python -m scripts.compute_model_metrics 2026-10-28
"""
import sys
from datetime import UTC, date, datetime, timedelta

from app.db import SessionLocal
from app.model_metrics import compute_night

night = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime.now(UTC).date() - timedelta(days=1)

with SessionLocal() as db:
    written = compute_night(db, night)
print(f"{night}: {written} metrics")
