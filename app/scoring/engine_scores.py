"""Scoring patients' hours through the inference engine (app/engine.py), and storing what it says.

Which hours: those with watch data (a wrist hour) in the last settings.scoring_lookback_hours that
the engine's model has no final score for yet. An hour is final once it has ended plus
settings.scoring_grace_minutes, for its last chunks. With so_far, the hours not final yet are
scored too, on the windows so far: that's the pace setting's provisional score of the current hour.

Each hour is stored as one server prediction per model (client_id server-<model>-<hour>, as the
hourly job always stored them): a provisional score is replaced in place as the hour goes on, then
by the final one, and a final score is never replaced by a provisional one. The engine says which
each is. A new release scores the hours again, as its own predictions. A chunk that arrives after
its hour was scored puts the hour's score back to provisional (reopen_hours), to be scored again.

A model that reads doses and check-ins (the engine's GET /v1/model says "events" in its needs, as the
transformer does) gets them with each call (score_context): the doses the patient logged as taken,
with the prescription's name and amount as written (the engine converts them to LEDD with the table the
model was trained with), the check-ins' answers as scores, and whether the patient has DBS.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import settings
from app.engine import MAX_HOURS, EngineClient, EngineError, EngineRefused
from app.model_metrics import answer_score
from app.models import (
    DoseEvent,
    Enrollment,
    Patient,
    Prediction,
    Prescription,
    QuestionnaireResponse,
    WristHour,
    as_utc,
)

logger = logging.getLogger("mednova.scoring")

PACK = "parkinsons"
# What the engine works out for a worn hour, besides each label's probabilities: P(OFF) and
# P(dyskinetic) if awake, P(asleep), P(any tremor), and the expected diary tremor (0 to 2).
# model_metrics.off_risk reads p_off and p_asleep; the portal's timeline reads them all.
SUMMARIES = ("p_off", "p_dyskinetic", "p_asleep", "p_any_tremor", "tremor_score")


def floor_hour(when: datetime) -> datetime:
    return as_utc(when).replace(minute=0, second=0, microsecond=0)


def hours_to_score(db: Session, patient: Patient, model_id: str, now: datetime, so_far: bool = False) -> list[datetime]:
    """The hours with watch data, within the lookback, that this model has no final score for.

    Without so_far, only hours that have ended plus the grace minutes; with it, the current one
    and any still in their grace minutes too.
    """
    final_from = floor_hour(now - timedelta(minutes=settings.scoring_grace_minutes))   # hasn't ended + grace
    last = floor_hour(now) + timedelta(hours=1) if so_far else final_from
    first = final_from - timedelta(hours=settings.scoring_lookback_hours)
    with_data = db.scalars(
        select(WristHour.hour_start)
        .where(WristHour.patient_id == patient.id, WristHour.hour_start >= first, WristHour.hour_start < last)
    ).all()
    scored = {as_utc(h) for h in db.scalars(
        select(Prediction.hour_start)
        .where(Prediction.patient_id == patient.id, Prediction.source == "server", Prediction.model_id == model_id,
               Prediction.final.is_(True), Prediction.hour_start >= first)
    ).all()}
    return sorted(as_utc(h) for h in with_data if as_utc(h) not in scored)


def reopen_hours(db: Session, patient_id, start_ms: float, end_ms: float) -> int:
    """A chunk from start_ms to end_ms arrived late, for hours already scored: their final scores go
    back to provisional, so the patient's next pace slot scores them again with it (the engine reads
    an hour's chunks afresh whenever it's asked for it). Returns how many. The caller commits.

    Only hours within the lookback, which hours_to_score asks for again: an older one keeps its final
    score rather than becoming provisional for good. Nothing without the engine (ENGINE_URL).
    """
    if not settings.engine_url:
        return 0
    now = datetime.now(UTC)
    lookback = floor_hour(now - timedelta(minutes=settings.scoring_grace_minutes)) - timedelta(
        hours=settings.scoring_lookback_hours)
    first = max(floor_hour(datetime.fromtimestamp(start_ms / 1000, tz=UTC)), lookback)
    end = datetime.fromtimestamp(end_ms / 1000, tz=UTC)
    return db.execute(
        update(Prediction)
        .where(Prediction.patient_id == patient_id, Prediction.source == "server", Prediction.final.is_(True),
               Prediction.hour_start >= first, Prediction.hour_start < end)
        .values(final=False)
    ).rowcount or 0


def batches(hours: list[datetime]) -> list[list[datetime]]:
    """The hours in groups of the engine's limit, each spanning under MAX_HOURS: the engine reads every
    hour between a call's first and last, so a call stays a few days at most however far apart they are."""
    groups: list[list[datetime]] = []
    for hour in hours:
        if groups and hour - groups[-1][0] < timedelta(hours=MAX_HOURS) and len(groups[-1]) < MAX_HOURS:
            groups[-1].append(hour)
        else:
            groups.append([hour])
    return groups


def server_output(hour: dict) -> dict:
    """What a prediction stores for one of the engine's hours (model_metrics.off_risk reads it), with
    its worn 10-s windows when the model scores windows ({"t": seconds into the hour, "p_off",
    "p_dyskinetic", "p_asleep", "p_any_tremor", "tremor"}, as the model gives them), for the
    portal's timeline zoomed in."""
    if not hour.get("worn"):
        return {"worn": False}
    out = {"worn": True, "probs": hour["probs"], **{k: hour[k] for k in SUMMARIES if hour.get(k) is not None}}
    if hour.get("windows"):
        out["windows"] = hour["windows"]
    return out


def save_scores(db: Session, patient: Patient, result: dict, now: datetime) -> int:
    """Store the engine's answer, one prediction per hour. Returns how many hours. The caller commits."""
    for hour_score in result["hours"]:
        hour = floor_hour(datetime.fromisoformat(hour_score["hour"]))
        values = {
            "patient_id": patient.id,
            "client_id": f"server-{result['model_id']}-{hour:%Y%m%dT%H}",
            "model_id": result["model_id"],
            "pack_id": PACK,
            "made_at": now,
            "hour_start": hour,
            "source": "server",
            "final": bool(hour_score["final"]),
            "output": server_output(hour_score),
            "payload": {"model_version": result["version"], "candidate": result["candidate"],
                        "scored_by": "engine", "worn_windows": hour_score.get("worn_windows", 0)},
            "received_at": now,
        }
        statement = insert(Prediction).values(id=uuid.uuid4(), **values)
        db.execute(statement.on_conflict_do_update(
            index_elements=["patient_id", "client_id"],
            set_={k: statement.excluded[k] for k in values if k not in ("patient_id", "client_id")},
            # A final score stays: only a provisional one is replaced, or anything by a final one.
            where=or_(Prediction.__table__.c.final.is_(False), statement.excluded.final.is_(True)),
        ))
    return len(result["hours"])


# How far before a call's first hour its doses and check-ins go: the model's past (2 h) and how long a
# dose stays marked (30 min), rounded up.
CONTEXT_BEFORE = timedelta(hours=3)


def score_context(db: Session, patient: Patient, hours: list[datetime]) -> dict:
    """What a model that reads events gets with a call: the doses taken and check-ins answered from
    CONTEXT_BEFORE the first hour to the end of the last, and the patient's DBS (None when not set)."""
    start, end = hours[0] - CONTEXT_BEFORE, hours[-1] + timedelta(hours=1)
    doses = db.execute(
        select(DoseEvent.taken_at, Prescription.name, Prescription.dose)
        .join(Prescription, Prescription.id == DoseEvent.medicine_id)
        .where(DoseEvent.patient_id == patient.id, DoseEvent.status == "taken",
               DoseEvent.taken_at >= start, DoseEvent.taken_at < end)
        .order_by(DoseEvent.taken_at)
    ).all()
    responses = db.scalars(
        select(QuestionnaireResponse)
        .where(QuestionnaireResponse.patient_id == patient.id, QuestionnaireResponse.condition == PACK,
               QuestionnaireResponse.answered_at >= start, QuestionnaireResponse.answered_at < end)
        .order_by(QuestionnaireResponse.answered_at)
    ).all()
    check_ins = []
    for response in responses:
        kinesia, tremor = answer_score(response, "kinesia"), answer_score(response, "tremor")
        if kinesia is not None or tremor is not None:
            check_ins.append({"answered_at": as_utc(response.answered_at).isoformat(), "kinesia": kinesia,
                              "tremor": tremor})
    return {"dbs": patient.dbs,
            "doses": [{"taken_at": as_utc(at).isoformat(), "name": name, "dose": dose or ""} for at, name, dose in doses],
            "check_ins": check_ins}


def score_patient(db: Session, patient: Patient, engine: EngineClient, model_id: str, now: datetime,
                  so_far: bool = False, needs: tuple | list = ()) -> int:
    """Score and store the patient's hours to score. Returns how many hours it stored. needs: what the
    served model reads (GET /v1/model); with "events", each call carries score_context."""
    stored = 0
    for group in batches(hours_to_score(db, patient, model_id, now, so_far)):
        context = score_context(db, patient, group) if "events" in needs else None
        result = engine.score(patient.id, patient.affected_side, group, context)
        if result["model_id"] != model_id:
            # The engine moved to another version since model() was asked: its hours are stored
            # under the model that scored them, and the next run fills in the rest for it.
            logger.info("engine now serves %s (was %s)", result["model_id"], model_id)
            model_id = result["model_id"]
        stored += save_scores(db, patient, result, now)
        db.commit()
    return stored


def parkinsons_patients(db: Session) -> list[Patient]:
    """Every enrolled patient whose plan is Parkinson's."""
    patients = db.scalars(
        select(Patient).join(Enrollment, Enrollment.patient_id == Patient.id).where(Enrollment.status == "active")
    ).all()
    return [p for p in patients if PACK in (p.conditions or [])]


def score_all(db: Session, engine: EngineClient, now: datetime) -> dict:
    """Score every Parkinson's patient's ended hours not scored yet.

    {model_id, patients, hours, skipped: {patient: why}, failed: {patient: why}}: skipped when the
    engine refused (the record lacks what the model needs), failed when it couldn't score.
    """
    served = engine.model()
    model_id, needs = served["model_id"], tuple(served.get("needs") or ())
    summary = {"model_id": model_id, "patients": 0, "hours": 0, "skipped": {}, "failed": {}}
    for patient in parkinsons_patients(db):
        try:
            stored = score_patient(db, patient, engine, model_id, now, needs=needs)
        except EngineRefused as exc:
            db.rollback()
            summary["skipped"][str(patient.id)] = str(exc)
            logger.warning("not scoring %s: %s", patient.id, exc)
            continue
        except EngineError as exc:
            db.rollback()
            summary["failed"][str(patient.id)] = str(exc)
            continue
        summary["patients"] += bool(stored)
        summary["hours"] += stored
    return summary
