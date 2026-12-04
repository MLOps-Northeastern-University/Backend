"""model_metrics: how the model in use is doing, one night (a UTC day) at a
time. scripts/compute_model_metrics.py works out a night and replaces its rows.

For each model (model_id set):
    predictions, off_risk_mean, nudge_rate, latency_ms_p95
        what the phones scored
    checkin_pairs, off_recall, off_precision, accuracy, brier
        each scored hour against the patient's check-in for that hour (OFF or
        not), for all patients and by sex, age group and DBS
    state_balanced_accuracy, dyskinetic_recall
        the server's state (OFF, ON, dyskinetic: the likeliest) against the
        check-in's movement answer; details hold the 3 x 3 table
    tremor_balanced_accuracy, tremor_recall
        the server's tremor (none, slight, severe) against the check-in's tremor
        answer; tremor_recall is "any tremor"; details hold the 3 x 3 table
    psi_<input>
        how far each input has drifted from the model's training data, over
        the last DRIFT_NIGHTS nights
    status_<status>
        what the phones did with the model (active, failed, rolled_back, ...)
For the data (model_id empty):
    wrist_hours, worn_hour_share, usable_hour_share, chunk_delay_minutes_p95
"""
import math
from collections import defaultdict
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.models import (
    ModelMetric,
    ModelStatus,
    ModelVersion,
    Patient,
    Prediction,
    QuestionnaireResponse,
    WatchChunk,
    WristHour,
    as_utc,
)
from app.packs import load_pack

# An off_risk at or above this counts as "off" when the model is measured
# against check-ins. The model's own nudge_above (0.8) is only for nudging.
OFF_CUTOFF = 0.5
# The kinesia scores the pipeline calls off (MLModel config/pipeline.yaml, kinesia_classes)
OFF_SCORES = {-3, -2, -1}
# A group's numbers are written only with at least this many patients. Fewer
# mean nothing, and could point to who the patients are. A dimension's groups
# (sex, age group) are written only when all of them have enough, or a small one
# could be worked out as "all" minus the others. "all" is always written
MIN_PATIENTS = 5
# MLModel's age groups (config/pipeline.yaml, bias age_bins and age_labels), from and below
AGE_GROUPS = [(0, 55, "<55"), (55, 65, "55-64"), (65, 200, "65+")]
# The model's waking states and tremor levels, in the order the 3 x 3 tables list them
STATES = ("off", "on", "dyskinetic")
TREMORS = ("none", "slight", "severe")
# An hour the model can use is worn and at least this much recorded (MLModel's min_valid_fraction)
MIN_VALID_FRACTION = 0.8
# Drift: a share of 0 counts as this, so an empty bin doesn't divide by 0
PSI_FLOOR = 1e-4
# Drift is worked out from the inputs of the night and the nights before it,
# and needs at least MIN_DRIFT_VALUES of them. With the same spread as in
# training, 16 values (one patient's day) give a PSI over 0.25 most nights;
# 200 give about 0.04
DRIFT_NIGHTS = 7
MIN_DRIFT_VALUES = 200


# ---------- Training statistics ----------


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The share of values below the first edge, between each pair of edges, and above the last."""
    return np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1) / len(values)


def training_stats(columns: dict[str, list[float | None]], source: str) -> dict:
    """model_versions.training_stats from the training rows' inputs: for each
    input its mean, spread, decile edges, and the share of rows between them."""
    features = {}
    for name, column in columns.items():
        values = np.array([v for v in column if v is not None and math.isfinite(v)], dtype=float)
        if len(values) == 0:
            continue
        # Many equal values (still_fraction is often 0) make fewer edges
        edges = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9)))
        features[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "edges": edges.tolist(),
            "shares": bin_shares(values, edges).tolist(),
        }
    return {"source": source, "rows": max((len(c) for c in columns.values()), default=0), "features": features}


def psi(feature_stats: dict, values: np.ndarray) -> float:
    """Population stability index of values against the training shares: about
    0 for the same spread; 0.1 to 0.25 a shift worth a look; over 0.25 a big one."""
    edges = np.array(feature_stats["edges"], dtype=float)
    trained = np.maximum(np.array(feature_stats["shares"], dtype=float), PSI_FLOOR)
    live = np.maximum(bin_shares(values, edges), PSI_FLOOR)
    return float(((live - trained) * np.log(live / trained)).sum())


# ---------- One night ----------


def age_group(age: int | None) -> str | None:
    return next((label for low, high, label in AGE_GROUPS if age is not None and low <= age < high), None)


def slices_of(patient: Patient | None) -> list[str]:
    slices = ["all"]
    if patient is not None and patient.sex:
        slices.append(f"sex={patient.sex}")
    if patient is not None and age_group(patient.age):
        slices.append(f"age_group={age_group(patient.age)}")
    if patient is not None and patient.dbs is not None:
        slices.append(f"dbs={'yes' if patient.dbs else 'no'}")
    return slices


def number(value) -> float | None:
    """A finite number from JSON, or None. True and False aren't numbers here."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def off_risk(prediction: Prediction) -> float | None:
    """The hour's OFF risk. The phone's model gives one number. The server's (app/scoring/) gives
    P(OFF | awake) and P(asleep), so its risk is P(OFF and awake) = P(OFF | awake) x (1 - P(asleep)):
    an hour the model thinks asleep never counts as OFF."""
    output = prediction.output
    if prediction.source == "server":
        if not isinstance(output, dict) or number(output.get("p_off")) is None:
            return None              # an hour with no worn window
        return number(output["p_off"]) * (1 - (number(output.get("p_asleep")) or 0.0))
    return number(output[0]) if isinstance(output, list) and output else None


def server_state(prediction: Prediction) -> int | None:
    """The server's likeliest waking state for the hour, as an index of STATES: OFF, ON (what's left)
    or dyskinetic, from its P(OFF) and P(dyskinetic) if awake. None for a phone's or an unworn hour."""
    output = prediction.output
    if prediction.source != "server" or not isinstance(output, dict):
        return None
    p_off, p_dys = number(output.get("p_off")), number(output.get("p_dyskinetic"))
    if p_off is None or p_dys is None:
        return None
    return int(np.argmax([p_off, max(0.0, 1.0 - p_off - p_dys), p_dys]))


def server_tremor(prediction: Prediction) -> tuple[int, float] | None:
    """The server's tremor for the hour: (likeliest level, an index of TREMORS; P(any tremor)). From its
    tremor probabilities, else its expected tremor (0 to 2). None for a phone's or an unworn hour."""
    output = prediction.output
    if prediction.source != "server" or not isinstance(output, dict):
        return None
    probs = (output.get("probs") or {}).get("tremor_now")
    if isinstance(probs, list) and len(probs) == 3 and all(number(p) is not None for p in probs):
        return int(np.argmax(probs)), 1.0 - float(probs[0])
    score, any_tremor = number(output.get("tremor_score")), number(output.get("p_any_tremor"))
    if score is None or any_tremor is None:
        return None
    return int(min(2, max(0, round(score)))), any_tremor


def class_agreement(prefix: str, classes: tuple, pairs: list[tuple]) -> list[tuple]:
    """(name, value, count, details) for (patient_id, model's class, check-in's class) pairs: the
    balanced accuracy (each answer the patient gives counts the same, so a model that always says the
    common one scores no better than chance) with the 3 x 3 table, rows the check-in, columns the model."""
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for _, said, told in pairs:
        matrix[told, said] += 1
    answered = matrix.sum(axis=1)
    recalls = [matrix[i, i] / answered[i] for i in range(len(classes)) if answered[i]]
    details = {"classes": list(classes), "matrix": matrix.tolist(), "patients": len({p[0] for p in pairs})}
    return [(f"{prefix}_balanced_accuracy", float(np.mean(recalls)) if recalls else None, len(pairs), details)]


def recall(name: str, pairs: list[tuple]) -> list[tuple]:
    """(name, value, count, details) for (patient_id, model said yes, patient said yes) pairs: of the hours
    the patient said yes, the share the model said yes too."""
    told = [p for p in pairs if p[2]]
    caught = sum(1 for p in told if p[1])
    details = {"cutoff": OFF_CUTOFF, "caught": caught, "told": len(told), "patients": len({p[0] for p in pairs})}
    return [(name, caught / len(told) if told else None, len(told), details)]


def answer_score(response: QuestionnaireResponse, question_id: str) -> int | None:
    """A check-in's answer to one question as the pack scores it: kinesia -3 to 3 (Asleep has
    none), tremor 0 to 2. None when it wasn't asked, wasn't answered, or has no score."""
    question = next((q for q in load_pack(response.condition)["questionnaire"]["questions"]
                     if q["id"] == question_id), None)
    answer = response.answers.get(question_id)
    if question is None or "scores" not in question or answer not in question.get("options", []):
        return None
    return question["scores"][question["options"].index(answer)]


def kinesia_score(response: QuestionnaireResponse) -> int | None:
    """The check-in's kinesia answer as the pack scores it (-3 to 3). None when
    it wasn't asked, wasn't answered, or was Asleep."""
    return answer_score(response, "kinesia")


def newest_per_hour(predictions: list[Prediction]) -> list[Prediction]:
    """One prediction per patient, model and hour: the last one made, if the phone scored the hour again."""
    # A phone may score an hour again, for example after a late chunk changed its
    # wrist hour. Counting both would weigh that hour twice in every metric.
    # Predictions with no hour_start can't be matched, so they are all kept.
    newest, other = {}, []
    for p in sorted(predictions, key=lambda p: as_utc(p.made_at or p.received_at)):
        if p.hour_start is None:
            other.append(p)
        else:
            newest[(p.patient_id, p.model_id, as_utc(p.hour_start))] = p
    return list(newest.values()) + other


def phone_predictions(db: Session, start: datetime, end: datetime) -> dict[str, list[Prediction]]:
    """What the models scored from start to end, by model: the phones' and the server's (each model
    has its own model_id). A prediction's time is its hour's, or when it was made."""
    # The hour first, so a prediction counts on the night of the hour it scored,
    # not the night a phone that was offline got round to sending it
    when = func.coalesce(Prediction.hour_start, Prediction.made_at, Prediction.received_at)
    by_model = defaultdict(list)
    for p in newest_per_hour(db.scalars(
        # Final scores only: a provisional one is an hour so far (Prediction.final)
        select(Prediction).where(Prediction.source.in_(("phone", "server")), Prediction.final.is_(True),
                                 when >= start, when < end)
    ).all()):
        by_model[p.model_id].append(p)
    return by_model


def agreement(pairs: list[tuple]) -> list[tuple]:
    """(name, value, count, details) for (patient_id, off_risk, reported off) pairs."""
    # off_recall: of the hours the patient said OFF, the share the model called OFF.
    # off_precision: of the model's OFF calls, the share the patient agreed with.
    # brier: the mean squared gap between the risk and the patient's 0 or 1 (lower is better).
    # Unlike accuracy it looks at how sure the model was, not only which side of the cut-off.
    risk = np.array([p[1] for p in pairs])
    off = np.array([p[2] for p in pairs], dtype=bool)
    said_off = risk >= OFF_CUTOFF
    tp, fp = int((said_off & off).sum()), int((said_off & ~off).sum())
    fn, tn = int((~said_off & off).sum()), int((~said_off & ~off).sum())
    details = {"cutoff": OFF_CUTOFF, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
               "patients": len({p[0] for p in pairs})}
    n = len(pairs)
    return [
        ("checkin_pairs", n, n, details),
        ("off_recall", tp / (tp + fn) if tp + fn else None, tp + fn, details),
        ("off_precision", tp / (tp + fp) if tp + fp else None, tp + fp, details),
        ("accuracy", (tp + tn) / n, n, details),
        ("brier", float(((risk - off) ** 2).mean()), n, details),
    ]


def compute_night(db: Session, night: date) -> int:
    """Work out one night's metrics, replacing any written for it before, and
    return how many were written."""
    start = datetime.combine(night, time(), UTC)
    end = start + timedelta(days=1)
    rows = []

    def add(model_id, name, value, count, slice="all", details=None):
        rows.append(ModelMetric(night=night, model_id=model_id, name=name, slice=slice,
                                value=None if value is None else float(value), count=count, details=details))

    models = {m.model_id: m for m in db.scalars(select(ModelVersion))}
    patients = {p.id: p for p in db.scalars(select(Patient))}

    by_model = phone_predictions(db, start, end)
    drift_window = phone_predictions(db, start - timedelta(days=DRIFT_NIGHTS - 1), end)

    # The newest check-in about each patient's hour that answered kinesia. One
    # that skipped it (only tremor, say) keeps the label; Asleep takes it away.
    # Tremor the same way, on its own.
    checkins, tremors = {}, {}
    for response in db.scalars(
        select(QuestionnaireResponse)
        .where(QuestionnaireResponse.period_start >= start, QuestionnaireResponse.period_start < end)
        .order_by(QuestionnaireResponse.answered_at)
    ):
        hour = (response.patient_id, as_utc(response.period_start))
        if "kinesia" in response.answers:
            checkins[hour] = kinesia_score(response)
        if "tremor" in response.answers:
            tremors[hour] = answer_score(response, "tremor")

    for model_id, scored in sorted(by_model.items()):
        model = models.get(model_id)
        add(model_id, "predictions", len(scored), len(scored), details={"patients": len({p.patient_id for p in scored})})

        risks = [r for r in map(off_risk, scored) if r is not None]
        if risks:
            add(model_id, "off_risk_mean", np.mean(risks), len(risks))
            nudge_above = number((model.output or {}).get("nudge_above")) if model else None
            if nudge_above is not None:
                add(model_id, "nudge_rate", np.mean([r >= nudge_above for r in risks]), len(risks),
                    details={"nudge_above": nudge_above})

        latencies = [v for v in (number(p.payload.get("latency_ms")) for p in scored) if v is not None]
        if latencies:
            add(model_id, "latency_ms_p95", np.percentile(latencies, 95), len(latencies),
                details={"p50": float(np.percentile(latencies, 50))})

        # Against the check-ins, for all patients and for each dimension whose
        # groups all have at least MIN_PATIENTS
        pairs_by_slice = defaultdict(list)
        # The server's states and tremor against the check-ins too (a phone's model gives OFF risk only)
        states_by_slice, dyskinetic_by_slice = defaultdict(list), defaultdict(list)
        tremor_by_slice, any_tremor_by_slice = defaultdict(list), defaultdict(list)
        for p in scored:
            hour = (p.patient_id, as_utc(p.hour_start)) if p.hour_start else None
            score = checkins.get(hour) if hour else None
            told_tremor = tremors.get(hour) if hour else None
            groups = slices_of(patients.get(p.patient_id))
            risk = off_risk(p)
            if score is not None and risk is not None:
                for name in groups:
                    pairs_by_slice[name].append((p.patient_id, risk, score in OFF_SCORES))
            state = server_state(p) if score is not None else None
            if state is not None:
                told = int(np.sign(score)) + 1                      # -3..-1 OFF, 0 ON, +1..+3 dyskinetic
                for name in groups:
                    states_by_slice[name].append((p.patient_id, state, told))
                    dyskinetic_by_slice[name].append((p.patient_id, state == 2, told == 2))
            tremor = server_tremor(p) if told_tremor is not None else None
            if tremor is not None:
                for name in groups:
                    tremor_by_slice[name].append((p.patient_id, tremor[0], told_tremor))
                    any_tremor_by_slice[name].append((p.patient_id, tremor[1] >= OFF_CUTOFF, told_tremor >= 1))
        held_back = {
            name.split("=")[0] for name, pairs in pairs_by_slice.items()
            if name != "all" and len({pair[0] for pair in pairs}) < MIN_PATIENTS
        }
        for name, pairs in sorted(pairs_by_slice.items()):
            if name.split("=")[0] in held_back:
                continue
            for metric, value, count, details in agreement(pairs):
                add(model_id, metric, value, count, name, details)
        for by_slice, measure in ((states_by_slice, lambda ps: class_agreement("state", STATES, ps)),
                                  (dyskinetic_by_slice, lambda ps: recall("dyskinetic_recall", ps)),
                                  (tremor_by_slice, lambda ps: class_agreement("tremor", TREMORS, ps)),
                                  (any_tremor_by_slice, lambda ps: recall("tremor_recall", ps))):
            small = {name.split("=")[0] for name, ps in by_slice.items()
                     if name != "all" and len({x[0] for x in ps}) < MIN_PATIENTS}
            for name, ps in sorted(by_slice.items()):
                if name.split("=")[0] in small:
                    continue
                for metric, value, count, details in measure(ps):
                    add(model_id, metric, value, count, name, details)

        # Drift of the inputs the model was given from its training data, over
        # DRIFT_NIGHTS nights. With too few the row has its count but no value
        stats = (model.training_stats or {}).get("features", {}) if model else {}
        if stats:
            given = [
                row for row in (p.payload.get("inputs") for p in drift_window[model_id])
                if isinstance(row, list) and len(row) == len(model.inputs) and all(number(v) is not None for v in row)
            ]
            for i, name in enumerate(model.inputs):
                if name in stats and given:
                    values = np.array([row[i] for row in given], dtype=float)
                    enough = len(values) >= MIN_DRIFT_VALUES
                    add(model_id, f"psi_{name}", psi(stats[name], values) if enough else None, len(values),
                        details={"nights": DRIFT_NIGHTS, "needed": MIN_DRIFT_VALUES,
                                 "mean": float(values.mean()), "training_mean": stats[name]["mean"]})

    # What the phones did with each model
    # Counted on the night the phone says it happened (its at, when sent). A status
    # sent twice is two rows (model_statuses has no client_id), so it counts twice.
    status_when = func.coalesce(ModelStatus.at, ModelStatus.received_at)
    for model_id, status, count in db.execute(
        select(ModelStatus.model_id, ModelStatus.status, func.count())
        .where(status_when >= start, status_when < end)
        .group_by(ModelStatus.model_id, ModelStatus.status)
        .order_by(ModelStatus.model_id, ModelStatus.status)
    ):
        add(model_id, f"status_{status}", count, count)

    # The data, whichever model scored it
    hours = db.scalars(select(WristHour).where(WristHour.hour_start >= start, WristHour.hour_start < end)).all()
    if hours:
        add(None, "wrist_hours", len(hours), len(hours), details={"patients": len({h.patient_id for h in hours})})
        judged = [h.worn for h in hours if h.worn is not None]
        if judged:
            add(None, "worn_hour_share", np.mean(judged), len(judged))
        usable = [h.status == "ok" and h.worn and h.valid_seconds >= MIN_VALID_FRACTION * 3600 for h in hours]
        add(None, "usable_hour_share", np.mean(usable), len(hours))

    # How long after a chunk ended it reached the server. A high p95 means phones
    # send their chunks late, so wrist hours fill in late, and the hourly scoring
    # (which scores each hour once) may have scored an hour before all of it came.
    delays = [
        (as_utc(received) - as_utc(chunk_end)).total_seconds() / 60
        for received, chunk_end in db.execute(
            select(WatchChunk.received_at, WatchChunk.end).where(WatchChunk.start >= start, WatchChunk.start < end)
        )
    ]
    if delays:
        add(None, "chunk_delay_minutes_p95", np.percentile(delays, 95), len(delays),
            details={"p50": float(np.percentile(delays, 50))})

    # Replace the night in one commit, so a run that fails part way leaves the old
    # numbers. Every row of the night goes, psi_p_off from scripts/check_drift.py
    # too, which is why the nightly model-metrics job runs before check-drift. After
    # running this by hand for an old night, run check_drift for that night again.
    db.execute(delete(ModelMetric).where(ModelMetric.night == night))
    db.add_all(rows)
    db.commit()
    return len(rows)
