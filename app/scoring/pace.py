"""The scoring pace: how often each patient's hours are scored through the engine.

A pace is a number of minutes that divides the hour (PACES), so its slots fall at the same minutes
of every hour. The slots start at the first minute after the grace period, when the hour before
has just become final:

    pace 60    :16 each hour: the hour that ended gets its final score, the current one its first
    pace 10    :06, :16, :26, ...
    pace 1     every minute (Live mode, with the watch sending a chunk a minute)

Each time, the patient's hours without a final score are scored, with the hour so far
(engine_scores.score_patient, so_far). A patient's own pace (enrollments.scoring_pace_minutes)
wins over SCORING_PACE_MINUTES.

Once a minute Cloud Scheduler calls POST /internal/scoring/dispatch (app/routers/internal.py),
which queues a Cloud Task for each patient due (app/cloud_tasks.py); each task calls POST
/internal/scoring/patients/{id}. Without a queue (a laptop, the tests) the dispatch scores them itself.
"""

from datetime import datetime

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Patient, as_utc
from app.scoring.engine_scores import parkinsons_patients

PACES = (1, 5, 10, 15, 30, 60)
LIVE_PACE = 1


def pace_of(patient: Patient) -> int:
    enrollment = patient.enrollment
    own = enrollment.scoring_pace_minutes if enrollment is not None else None
    return own if own in PACES else settings.scoring_pace_minutes


def minute_of(now: datetime) -> int:
    """Minutes since 1970 UTC: its remainder by 60 is the minute of the hour."""
    return int(as_utc(now).timestamp() // 60)


def is_due(pace: int, now: datetime) -> bool:
    return (minute_of(now) - (settings.scoring_grace_minutes + 1)) % pace == 0


def due_patients(db: Session, now: datetime) -> list[Patient]:
    """The Parkinson's patients whose pace has a slot this minute."""
    return [p for p in parkinsons_patients(db) if is_due(pace_of(p), now)]
