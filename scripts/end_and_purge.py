"""Nightly: end monitoring whose window has run out, and delete monitoring data kept past
DATA_RETENTION_DAYS after monitoring ended (app/retention.py). Safe to run again.

Usage:
    python -m scripts.end_and_purge             # do it
    python -m scripts.end_and_purge --dry-run   # only say what it would do
"""
import logging
import sys

from app.db import SessionLocal
from app.push import notify_token
from app.retention import due_for_purge, purge_patient, window_ended

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
dry_run = "--dry-run" in sys.argv[1:]

with SessionLocal() as db:
    ended = window_ended(db)
    patients = due_for_purge(db)
    counts = {patient.id: purge_patient(db, patient) for patient in patients}
    if dry_run:
        db.rollback()
    else:
        db.commit()
        for _, token in ended:
            notify_token(token, "enrollment_ended")

verb = "Would end" if dry_run else "Ended"
print(f"{verb} {len(ended)} monitoring window(s) that ran out.")
verb = "Would delete" if dry_run else "Deleted"
for patient_id, rows in counts.items():
    # IDs and counts only, never names
    print(f"{verb} monitoring data of patient {patient_id}: {sum(rows.values())} rows")
if not counts:
    print("No patient data due for deletion.")
