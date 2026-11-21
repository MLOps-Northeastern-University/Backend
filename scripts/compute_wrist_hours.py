"""Work out wrist_hours again from every stored watch chunk: for chunks sent
before wrist hours existed, or after changing WRIST_NONWEAR_MINUTES. New
chunks don't need it, they update their hours as they arrive.

Usage:
    python -m scripts.compute_wrist_hours
"""
from sqlalchemy import func, select

from app.db import SessionLocal
from app.models import WatchChunk
from app.wrist_hours import HOUR_MS, update_hours

# Hours worked out per step, so only a few hours of chunks are in memory at once
STEP_MS = 6 * HOUR_MS

with SessionLocal() as db:
    patients = db.execute(
        select(
            WatchChunk.patient_id,
            func.min(WatchChunk.start_ms),
            func.max(WatchChunk.start_ms + WatchChunk.samples * 1000 / WatchChunk.rate_hz),
        ).group_by(WatchChunk.patient_id)
    ).all()
    for patient_id, first_ms, last_ms in patients:
        written = 0
        for start_ms in range(first_ms // HOUR_MS * HOUR_MS, int(last_ms) + 1, STEP_MS):
            written += update_hours(db, patient_id, start_ms, min(start_ms + STEP_MS, float(last_ms)))
            db.commit()
        print(f"Patient {patient_id}: {written} hours")
    print(f"Done: {len(patients)} patients with watch chunks.")
