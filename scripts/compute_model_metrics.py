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

# Yesterday in UTC by default: the nightly model-metrics Cloud Run job (02:00 UTC)
# runs it with no argument, after the day has ended. A date works out one night
# again, after a fix or for nights the job missed.
night = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime.now(UTC).date() - timedelta(days=1)

# compute_night replaces every model_metrics row of the night, check_drift's
# psi_p_off among them, so on a night worked out again by hand, run
# scripts/check_drift.py for it afterwards too.
with SessionLocal() as db:
    written = compute_night(db, night)
print(f"{night}: {written} metrics")
