"""Nightly: end monitoring whose window has run out, and delete monitoring data kept past
DATA_RETENTION_DAYS after monitoring ended (app/retention.py). Safe to run again.

It also keeps the inference engine's copy of the watch chunks whole (app/chunk_copies.py, when
WATCH_CHUNKS is set): first any stored chunk whose copy is missing is copied, then a purged
patient's copies go with their rows, and so does what the engine kept of their hours
(ENGINE_STORE). Copied first, so a purge whose commit fails leaves rows and copies to try again
the next night, never copies of deleted rows.

Usage:
    python -m scripts.end_and_purge             # do it
    python -m scripts.end_and_purge --dry-run   # only say what it would do
"""
import logging
import sys

from app.chunk_copies import chunk_copies, sync
from app.config import settings
from app.db import SessionLocal
from app.engine_store import delete_patient as delete_engine_hours
from app.push import notify_token
from app.retention import archive_ended, due_for_purge, purge_patient, window_ended

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
dry_run = "--dry-run" in sys.argv[1:]
copies = chunk_copies()

with SessionLocal() as db:
    copied = sync(db, copies, dry_run=dry_run) if copies is not None else None
    ended = window_ended(db)
    archived = archive_ended(db)
    patients = due_for_purge(db)
    counts = {}
    for patient in patients:
        if not dry_run:
            if copies is not None:
                copies.delete_patient(patient.id)
            if settings.engine_store:
                delete_engine_hours(settings.engine_store, patient.id)
        counts[patient.id] = purge_patient(db, patient)
    if dry_run:
        db.rollback()
    else:
        db.commit()
        for _, token in ended:
            notify_token(token, "enrollment_ended")

if copied is not None:
    verb = "Would copy" if dry_run else "Copied"
    print(f"{verb} {copied} watch chunk(s) missing from the engine's copy.")
verb = "Would end" if dry_run else "Ended"
print(f"{verb} {len(ended)} monitoring window(s) that ran out.")
verb = "Would archive" if dry_run else "Archived"
print(f"{verb} {len(archived)} patient(s) whose monitoring ended {settings.archive_after_days}+ day(s) ago.")
verb = "Would delete" if dry_run else "Deleted"
for patient_id, rows in counts.items():
    # IDs and counts only, never names
    print(f"{verb} monitoring data of patient {patient_id}: {sum(rows.values())} rows")
if not counts:
    print("No patient data due for deletion.")
