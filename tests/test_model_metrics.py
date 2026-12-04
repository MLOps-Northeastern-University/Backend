"""Nightly model metrics (app/model_metrics.py)."""
from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import func, select

from app.enrollment import create_patient_with_code
from app.model_metrics import DRIFT_NIGHTS, MIN_DRIFT_VALUES, MIN_PATIENTS, compute_night, psi, training_stats
from app.models import ModelMetric, ModelStatus, ModelVersion, Prediction, QuestionnaireResponse, WatchChunk, WristHour
from app.phone_models import WRIST_FEATURES, parkinsons_demo

# Every test works out the night of NIGHT (one UTC day) and scores hours from HOUR, 14:00 that day.
# INPUTS are the seven wrist features of the demo model's second test case, in WRIST_FEATURES order,
# so a prediction made with them looks like one a phone would send for an ordinary hour.
NIGHT = date(2026, 11, 14)
HOUR = datetime(2026, 11, 14, 14, tzinfo=UTC)
MODEL = "parkinsons-risk-demo-v1"
INPUTS = [0.07, 0.06, 0.17, 0.12, 0.011, 0.014, 0.157]

# The Parkinson's pack's kinesia options
OFF = "Discomforting akinesia (stiff and slow)"
GOOD = "Good"
ASLEEP = "Asleep"


def register(db, stats=None):
    """Put the Parkinson's demo model in the registry, active for every patient. Its nudge_above is 0.8.
    stats are its training statistics; without them no psi_ rows can be worked out."""
    entry = parkinsons_demo(1, (0.99, 0.11))
    db.add(ModelVersion(**entry, tflite_path=f"{MODEL}.tflite", sha256="0" * 64, size_bytes=1, status="active",
                        rollout_percent=100, training_stats=stats))
    db.commit()


def patient(db, sex="male", age=67):
    made, _ = create_patient_with_code(db, full_name="Test Patient", phone="+1 555 0100", age=age, sex=sex,
                                       conditions=["parkinsons"])
    return made


def predict(db, who, risk, hour=HOUR, minutes_after=70, inputs=INPUTS, model_id=MODEL):
    db.add(Prediction(
        patient_id=who.id, client_id=str(uuid4()), model_id=model_id, pack_id="parkinsons",
        made_at=hour + timedelta(minutes=minutes_after), hour_start=hour, source="phone", output=[risk],
        payload={"inputs": inputs, "output": [risk], "latency_ms": 3},
    ))
    db.commit()


def check_in(db, who, kinesia=None, hour=HOUR, minutes_after=80, **other_answers):
    """One Parkinson's check-in about the hour starting at hour. With kinesia None the question is left
    out of the answers altogether, and other_answers adds the pack's other questions, such as tremor."""
    db.add(QuestionnaireResponse(
        patient_id=who.id, client_id=str(uuid4()), condition="parkinsons", pack_version=2,
        answers=({"kinesia": kinesia} if kinesia else {}) | other_answers,
        answered_at=hour + timedelta(minutes=minutes_after),
        period_start=hour, period_end=hour + timedelta(hours=1),
    ))
    db.commit()


def metrics(db, night=NIGHT) -> dict:
    compute_night(db, night)
    db.expire_all()
    return {(m.model_id, m.name, m.slice): m for m in db.scalars(select(ModelMetric).where(ModelMetric.night == night))}


# The four hours put one pair in each cell of the confusion matrix at the 0.5 cut-off: 0.9 and OFF (tp),
# 0.6 and Good (fp), 0.3 and OFF (fn), 0.1 and Good (tn). Recall, precision and accuracy all come out at
# 0.5, the details must hold each count, and brier is checked against the four squared errors by hand.
def test_scored_hours_measured_against_check_ins(db):
    register(db)
    who = patient(db)
    # (off_risk, what the patient said): one of each in the confusion matrix
    for hours, (risk, said) in enumerate([(0.9, OFF), (0.6, GOOD), (0.3, OFF), (0.1, GOOD)]):
        predict(db, who, risk, HOUR + timedelta(hours=hours))
        check_in(db, who, said, HOUR + timedelta(hours=hours))

    found = metrics(db)

    def value(name):
        return found[(MODEL, name, "all")].value

    assert found[(MODEL, "checkin_pairs", "all")].count == 4
    assert (value("off_recall"), value("off_precision"), value("accuracy")) == (0.5, 0.5, 0.5)
    assert value("brier") == pytest.approx((0.1 ** 2 + 0.6 ** 2 + 0.7 ** 2 + 0.1 ** 2) / 4)
    assert found[(MODEL, "accuracy", "all")].details == {"cutoff": 0.5, "tp": 1, "fp": 1, "fn": 1, "tn": 1,
                                                         "patients": 1}


def test_off_cut_off_is_half_and_nudges_keep_their_own(db):
    register(db)
    who = patient(db)
    predict(db, who, 0.6)
    check_in(db, who, OFF)

    found = metrics(db)

    # 0.6 counts as off for measuring, but is under the 0.8 nudge
    assert found[(MODEL, "off_recall", "all")].value == 1.0
    assert found[(MODEL, "nudge_rate", "all")].value == 0.0
    assert found[(MODEL, "nudge_rate", "all")].details == {"nudge_above": 0.8}


def test_asleep_and_unmatched_hours_are_left_out(db):
    register(db)
    who = patient(db)
    predict(db, who, 0.9)
    check_in(db, who, OFF)
    predict(db, who, 0.9, HOUR + timedelta(hours=1))
    check_in(db, who, ASLEEP, HOUR + timedelta(hours=1))
    predict(db, who, 0.9, HOUR + timedelta(hours=2))  # no check-in
    check_in(db, who, OFF, HOUR + timedelta(hours=3))  # no prediction

    found = metrics(db)

    assert found[(MODEL, "predictions", "all")].value == 3
    assert found[(MODEL, "checkin_pairs", "all")].value == 1


# A phone can score the same hour twice, and a patient can answer about it twice. Only the newest of
# each is used (newest_per_hour, and check-ins read in answered_at order), so the pair is 0.2 against
# Good, a true negative. Had the older prediction or the older check-in been used, it would not be.
def test_newest_prediction_and_check_in_for_an_hour_count(db):
    register(db)
    who = patient(db)
    predict(db, who, 0.9, minutes_after=65)
    predict(db, who, 0.2, minutes_after=75)  # the phone scored the hour again
    check_in(db, who, OFF, minutes_after=70)
    check_in(db, who, GOOD, minutes_after=90)  # and the patient changed their answer

    found = metrics(db)

    assert found[(MODEL, "predictions", "all")].value == 1
    assert found[(MODEL, "accuracy", "all")].details["tn"] == 1


def test_a_later_check_in_without_kinesia_keeps_the_label(db):
    register(db)
    who = patient(db)
    predict(db, who, 0.9)
    check_in(db, who, OFF, minutes_after=70)
    check_in(db, who, tremor="Slight", minutes_after=90)
    # A later Asleep does take the label away
    predict(db, who, 0.9, HOUR + timedelta(hours=1))
    check_in(db, who, OFF, HOUR + timedelta(hours=1), minutes_after=70)
    check_in(db, who, ASLEEP, HOUR + timedelta(hours=1), minutes_after=90)

    found = metrics(db)

    assert found[(MODEL, "checkin_pairs", "all")].value == 1
    assert found[(MODEL, "off_recall", "all")].value == 1.0


# Slices by sex and by age group are written only when every group in that dimension has at least
# MIN_PATIENTS (5) patients, so a slice never describes one or two people who could be picked out.
# The next two tests cover the other side: a small group, and a single patient who gets only "all".
# All ten patients here are 65 or over, so the age dimension has one group, 65+.
def test_groups_of_five_patients_are_written(db):
    register(db)
    people = [patient(db, "male", 67) for _ in range(MIN_PATIENTS)] + [patient(db, "female", 70)
                                                                       for _ in range(MIN_PATIENTS)]
    for who in people:
        predict(db, who, 0.9)
        check_in(db, who, OFF)

    slices = {key[2] for key in metrics(db) if key[1] == "checkin_pairs"}

    assert slices == {"all", "sex=male", "sex=female", "age_group=65+"}


def test_a_small_group_holds_back_its_whole_dimension(db):
    register(db)
    # 5 men and 1 woman: "all" minus "sex=male" would be the woman's numbers
    people = [patient(db, "male", 67) for _ in range(MIN_PATIENTS)] + [patient(db, "female", 67)]
    for who in people:
        predict(db, who, 0.9)
        check_in(db, who, OFF)

    slices = {key[2] for key in metrics(db) if key[1] == "checkin_pairs"}

    assert slices == {"all", "age_group=65+"}


def test_one_patient_still_gets_the_all_numbers(db):
    register(db)
    who = patient(db)
    predict(db, who, 0.9)
    check_in(db, who, OFF)

    assert {key[2] for key in metrics(db) if key[1] == "checkin_pairs"} == {"all"}


def test_working_out_a_night_again_replaces_it(db):
    register(db)
    who = patient(db)
    predict(db, who, 0.9)
    check_in(db, who, OFF)

    first = len(metrics(db))
    again = len(metrics(db))

    assert first == again == db.scalar(select(func.count()).select_from(ModelMetric))


# First psi() on its own: a sample with the training spread scores under 0.1, and one whose mean has moved
# by 2.5 standard deviations scores over 0.25, the line for a big shift. Then the nightly job: 200 inputs
# from the night and the days before it are enough for a number. The one prediction DRIFT_NIGHTS days back
# is outside the window, which the count of exactly MIN_DRIFT_VALUES shows.
def test_inputs_drifting_from_the_training_data(db):
    rng = np.random.default_rng(0)
    trained = rng.normal(0.07, 0.02, 2000)
    stats = training_stats({"move_mean": trained.tolist()}, "test")

    assert psi(stats["features"]["move_mean"], rng.normal(0.07, 0.02, 500)) < 0.1
    assert psi(stats["features"]["move_mean"], rng.normal(0.12, 0.02, 500)) > 0.25

    # Two patients' last 100 hours, over the night and the ones before it, with the training spread
    register(db, training_stats({name: trained.tolist() for name in WRIST_FEATURES}, "test"))
    people = [patient(db), patient(db)]
    for hours in range(MIN_DRIFT_VALUES // 2):
        for who in people:
            predict(db, who, 0.5, HOUR - timedelta(hours=hours), inputs=rng.normal(0.07, 0.02, 7).tolist())
    predict(db, people[0], 0.5, HOUR - timedelta(days=DRIFT_NIGHTS))  # too long ago

    found = metrics(db)

    drift = {key[1]: m for key, m in found.items() if key[1].startswith("psi_")}
    assert set(drift) == {f"psi_{name}" for name in WRIST_FEATURES}
    assert {m.count for m in drift.values()} == {MIN_DRIFT_VALUES}
    # Inputs spread as in training aren't a drift
    assert all(m.value < 0.1 for m in drift.values())


def test_too_few_inputs_give_no_drift_number(db):
    register(db, training_stats({name: np.linspace(0, 0.2, 100).tolist() for name in WRIST_FEATURES}, "test"))
    who = patient(db)
    for hours in range(3):
        predict(db, who, 0.5, HOUR + timedelta(hours=hours))

    found = metrics(db)

    drift = found[(MODEL, "psi_move_mean", "all")]
    assert (drift.value, drift.count) == (None, 3)
    assert drift.details["needed"] == MIN_DRIFT_VALUES
    assert drift.details["mean"] == pytest.approx(0.07)


def test_no_drift_numbers_without_training_statistics(db):
    register(db)
    predict(db, patient(db), 0.5)

    assert not [key for key in metrics(db) if key[1].startswith("psi_")]


def test_what_the_phones_did_with_the_model(db):
    who = patient(db)
    for status in ("failed", "failed", "active"):
        db.add(ModelStatus(patient_id=who.id, model_id=MODEL, status=status, at=HOUR))
    db.commit()

    found = metrics(db)

    assert (found[(MODEL, "status_failed", "all")].value, found[(MODEL, "status_active", "all")].value) == (2, 1)


# The data rows have no model_id. Of the three hours only the first is usable: one is recorded but not
# worn, and one is worn but has 30 s of data, under MIN_VALID_FRACTION of the hour. The chunks reach the
# server 2, 4 and 30 minutes after they end, so the median delay is 4 minutes.
def test_data_health_numbers(db):
    who = patient(db)
    hours = [("ok", True, 3600), ("ok", False, 3600), ("insufficient_data", True, 30)]
    for n, (status, worn, seconds) in enumerate(hours):
        db.add(WristHour(
            patient_id=who.id, hour_start=HOUR + timedelta(hours=n), wrist="most_affected", chunk_count=6,
            valid_seconds=seconds, worn_seconds=seconds if worn else 0, worn=worn, n_gaps=0, n_clipped=0,
            status=status, feature_spec_version=3,
        ))
    for delay in (2, 4, 30):
        start = HOUR + timedelta(minutes=delay)
        db.add(WatchChunk(
            patient_id=who.id, client_id=str(uuid4()), start=start, end=start + timedelta(minutes=10),
            start_ms=0, rate_hz=100, units="g", counts_per_g=4096, samples=1, wrist="most_affected",
            worn_minutes=10, format="CLA1+gzip", sha256="0" * 64, data=b"",
            received_at=start + timedelta(minutes=10 + delay),
        ))
    db.commit()

    found = metrics(db)

    assert found[(None, "wrist_hours", "all")].value == 3
    assert found[(None, "worn_hour_share", "all")].value == pytest.approx(2 / 3)
    assert found[(None, "usable_hour_share", "all")].value == pytest.approx(1 / 3)
    assert found[(None, "chunk_delay_minutes_p95", "all")].details["p50"] == 4


# The other tests write rows straight to the database. This one sends them through the API, so it would
# catch the upload routes storing hour_start or period_start in a form compute_night can't pair, such as a
# time that isn't read as UTC: the check-in and the prediction would then never meet.
def test_check_in_and_prediction_sent_by_the_app_are_matched(client, db, sign_in, patient_user):
    register(db)
    _, code = create_patient_with_code(db, full_name="Test Patient", phone="+1 555 0100", age=67, sex="male",
                                       conditions=["parkinsons"])
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})
    hour = "2026-11-14T14:00:00Z"
    client.post("/v1/me/predictions", json={"predictions": [{
        "client_id": "p1", "model_id": MODEL, "pack_id": "parkinsons", "made_at": "2026-11-14T15:10:00Z",
        "hour_start": hour, "inputs": INPUTS, "output": [0.9], "latency_ms": 3,
    }]})
    client.post("/v1/me/responses", json={
        "client_id": "c1", "condition": "parkinsons", "answered_at": "2026-11-14T15:20:00Z",
        "period_start": hour, "answers": {"kinesia": OFF},
    })

    found = metrics(db)

    assert found[(MODEL, "off_recall", "all")].value == 1.0


# ---- the server's states and tremor against the check-ins -----------------------------------------------

SLIGHT_DYS = "Slight dyskinesia (a little extra movement)"


def server_score(db, who, hour, p_off, p_dys, tremor_probs, model_id="parkinsons-risk-v2"):
    db.add(Prediction(
        patient_id=who.id, client_id=str(uuid4()), model_id=model_id, pack_id="parkinsons", source="server",
        made_at=hour + timedelta(minutes=70), hour_start=hour, final=True,
        output={"worn": True, "p_off": p_off, "p_dyskinetic": p_dys, "p_asleep": 0.0,
                "p_any_tremor": 1 - tremor_probs[0], "tremor_score": tremor_probs[1] + 2 * tremor_probs[2],
                "probs": {"tremor_now": tremor_probs}},
        payload={},
    ))
    db.commit()


def test_the_servers_states_and_tremor_are_measured_with_their_tables(db):
    who = patient(db)
    # (P(OFF), P(dyskinetic), tremor probs) against (movement answer, tremor answer)
    hours = [((0.7, 0.1, [0.8, 0.1, 0.1]), (OFF, "None")),          # OFF right, no tremor right
             ((0.1, 0.1, [0.2, 0.7, 0.1]), (GOOD, "Slight")),       # ON right, slight right
             ((0.1, 0.6, [0.9, 0.05, 0.05]), (SLIGHT_DYS, "Severe")),  # dyskinetic right, severe missed
             ((0.6, 0.1, [0.1, 0.2, 0.7]), (SLIGHT_DYS, "Severe"))]    # said OFF, was dyskinetic; severe right
    for k, ((p_off, p_dys, tremor), (said, shaking)) in enumerate(hours):
        server_score(db, who, HOUR + timedelta(hours=k), p_off, p_dys, tremor)
        check_in(db, who, said, HOUR + timedelta(hours=k), tremor=shaking)

    found = metrics(db)
    model = "parkinsons-risk-v2"
    state = found[(model, "state_balanced_accuracy", "all")]
    assert state.details["classes"] == ["off", "on", "dyskinetic"]
    assert state.details["matrix"] == [[1, 0, 0], [0, 1, 0], [1, 0, 1]]      # rows: check-in, columns: model
    assert state.value == pytest.approx((1 + 1 + 0.5) / 3)
    assert found[(model, "dyskinetic_recall", "all")].value == 0.5
    tremor = found[(model, "tremor_balanced_accuracy", "all")]
    assert tremor.details["matrix"] == [[1, 0, 0], [0, 1, 0], [1, 0, 1]]
    assert tremor.value == pytest.approx((1 + 1 + 0.5) / 3)
    assert found[(model, "tremor_recall", "all")].value == pytest.approx(2 / 3)   # any tremor: 2 of 3 caught


def test_a_dbs_group_is_written_like_sex_and_age(db):
    register(db)
    for k in range(MIN_PATIENTS):
        for dbs in (True, False):
            who = patient(db)
            who.dbs = dbs
            db.commit()
            predict(db, who, 0.9, HOUR + timedelta(hours=k))
            check_in(db, who, OFF, HOUR + timedelta(hours=k))
    found = metrics(db)
    assert found[(MODEL, "accuracy", "dbs=yes")].value == 1.0 and found[(MODEL, "accuracy", "dbs=no")].value == 1.0
