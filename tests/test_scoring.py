"""Scoring with the released model on the server (app/scoring/): the inputs are cut as the data pipeline
cuts them, each hour is scored once per model, and the patients the model can't score are skipped.

Needs the MLModel checkout next to this one (MLMODEL_DIR), for the pipelines' code; skipped without it.
The model here is a stand-in with the model pipeline's spec; test_v1_scores_live_watch_data uses the
real v1 when V1_BUNDLE and harnet10 (MODEL_HARNET_HUB) are on this machine.
"""
import json
import os
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.scoring import pipelines

try:
    pipelines.use_pipelines()
except pipelines.PipelinesMissing:
    pytest.skip("no MLModel checkout at MLMODEL_DIR", allow_module_level=True)

from data_pipeline import sensor  # noqa: E402
from model_pipeline.core.data import WindowSpec  # noqa: E402
from model_pipeline.core.model import Predictions  # noqa: E402

from app.models import DoseEvent, Prediction, Prescription  # noqa: E402
from app.scoring.bundle import ReleasedModel  # noqa: E402
from app.scoring.inputs import Span, dose_mg, events_for, windows_for  # noqa: E402
from app.scoring.outputs import p_off  # noqa: E402
from app.scoring.score import score_all  # noqa: E402
from tests.test_patient_app import chunk_body, enrolled  # noqa: E402

START = datetime(2026, 11, 2, 9, tzinfo=UTC)          # an hour boundary
HOUR_MS = 3_600_000


def moving_counts(seconds, seed=0):
    """A wrist moving about at 100 Hz, as counts at 4096 per g, with the watch worn the usual way:
    the along-arm axis (X) below 0 g on average (above it would mean strapped on turned round)."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * 100) / 100
    xyz = np.column_stack([-0.3 + 0.1 * np.sin(2 * np.pi * 0.5 * t), rng.normal(0, 0.03, len(t)),
                           0.9 + rng.normal(0, 0.02, len(t))])
    return (xyz * 4096).astype(np.int16)


def upload(client, start, seconds, worn=True, seed=0):
    body = chunk_body(int(start.timestamp() * 1000), moving_counts(seconds, seed))
    if not worn:
        body["worn_minutes"] = 0
    assert client.post("/v1/me/watch-chunks", json=body).status_code == 201


@pytest.fixture
def patient(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    patient.affected_side, patient.dbs = "left", False
    db.commit()
    return patient


class StandIn:
    """A model with the model pipeline's spec that says P(OFF) 0.25 for every hour, and counts its calls."""

    family, needs = "stand_in", ("windows",)
    spec = WindowSpec(version=1, seconds=10, rate_hz=30, axes=3)

    def __init__(self):
        self.datasets = []

    def predict(self, data):
        self.datasets.append(data)
        n = len(data.hours)
        state = np.tile([0.05, 0.1, 0.1, 0.5, 0.1, 0.1, 0.05], (n, 1))
        return Predictions(hours=data.hours, probs={"state_now": state, "sleep_now": np.tile([0.9, 0.1], (n, 1)),
                                                    "tremor_now": np.tile([0.8, 0.15, 0.05], (n, 1))})


def released(model):
    return ReleasedModel(version=1, model_id="parkinsons-risk-v1", candidate="window_logistic", model=model, stats={})


# ---- the windows: the data pipeline's own cut ------------------------------------------------------

def data_pipeline_cut(counts, wrist):
    """The same samples through data_pipeline.sensor directly: cut, then oriented for a watch worn
    the usual way (training mirrors one wrist, orientation.mirror_wrist, so both read alike)."""
    samples = pd.DataFrame({"Time": np.arange(len(counts)) / 100, "X": counts[:, 0] / 4096,
                            "Y": counts[:, 1] / 4096, "Z": counts[:, 2] / 4096})
    cut = sensor.hour_windows(samples, 0, pipelines.data_config())
    sensor.orient(cut["signal"], False, wrist, pipelines.data_config())
    return cut


def test_the_windows_are_the_data_pipelines_cut(client, db, patient):
    upload(client, START, 120)
    windows = windows_for(db, patient, Span(START, 1), StandIn.spec)
    direct = data_pipeline_cut(moving_counts(120), "left")
    assert np.array_equal(windows.time_s, direct["time_s"]) and len(windows.time_s) == 12
    assert np.allclose(windows.signal, direct["signal"], atol=1e-6)            # value for value
    assert windows.signal.shape[1:] == (3, 300) and windows.worn.all()


def test_a_watch_strapped_on_turned_round_is_turned_back(client, db, patient):
    counts = moving_counts(60)
    counts[:, :2] *= -1                                                        # X and Y the other way
    body = chunk_body(int(START.timestamp() * 1000), counts)
    assert client.post("/v1/me/watch-chunks", json=body).status_code == 201
    turned = windows_for(db, patient, Span(START, 1), StandIn.spec).signal

    assert np.allclose(turned, data_pipeline_cut(moving_counts(60), "left")["signal"], atol=1e-4)


def test_a_right_wrist_is_read_as_a_left_one(client, db, patient):
    upload(client, START, 60)
    left = windows_for(db, patient, Span(START, 1), StandIn.spec).signal.copy()
    patient.affected_side = "right"
    right = windows_for(db, patient, Span(START, 1), StandIn.spec).signal
    assert not np.allclose(left, right) and np.allclose(np.abs(left), np.abs(right))   # an axis flipped


def test_a_chunk_the_watch_says_wasnt_worn_gives_unworn_windows(client, db, patient):
    upload(client, START, 60, worn=False)
    assert not windows_for(db, patient, Span(START, 1), StandIn.spec).worn.any()


# ---- scoring -------------------------------------------------------------------------------------

def test_each_hour_with_data_is_scored_once_per_model(client, db, patient):
    for hour in range(2):
        upload(client, START + timedelta(hours=hour), 120, seed=hour)
    model = StandIn()
    now = START + timedelta(hours=3)

    first = score_all(db, released(model), now)
    again = score_all(db, released(model), now)

    assert first["hours"] == 2 and again["hours"] == 0
    stored = (db.query(Prediction).filter_by(patient_id=patient.id, source="server")
              .order_by(Prediction.hour_start).all())
    assert [p.hour_start.replace(tzinfo=UTC) for p in stored] == [START, START + timedelta(hours=1)]
    assert p_off(stored[0]) == pytest.approx(0.25) and stored[0].output["p_asleep"] == pytest.approx(0.1)
    # Each hour is scored with the 7 days before it, for the patient baseline.
    assert len(model.datasets[0].hours) == 7 * 24 + 2


def test_an_hour_that_hasnt_ended_isnt_scored(client, db, patient):
    upload(client, START, 120)
    summary = score_all(db, released(StandIn()), START + timedelta(minutes=30))
    assert summary["hours"] == 0


def test_a_patient_without_an_affected_side_is_skipped(client, db, patient):
    patient.affected_side = None
    db.commit()
    upload(client, START, 120)
    summary = score_all(db, released(StandIn()), START + timedelta(hours=2))
    assert summary["hours"] == 0 and "affected side" in summary["skipped"][str(patient.id)]


# ---- events: doses with their LEDD -----------------------------------------------------------------

@pytest.mark.parametrize("name, dose, mg", [
    ("Carbidopa/Levodopa", "25/100 mg", 100),
    ("Levodopa/Carbidopa", "100/25 mg", 100),
    ("Pramipexole", "0.25 mg", 0.25),
    ("Carbidopa/Levodopa", "1 tablet", 1),
    ("Carbidopa/Levodopa CR", "50/200 mg", 200),       # a form after the name
    ("Carbidopa/Levodopa", "25/100/200", None),        # doesn't line up with the name: never guessed
])
def test_the_levodopa_dose_is_read_by_its_place_in_the_name(name, dose, mg):
    assert dose_mg(name, dose) == mg


def test_a_logged_dose_becomes_an_event_with_its_ledd(client, db, patient):
    medicine = Prescription(patient_id=patient.id, name="Carbidopa/Levodopa CR", dose="50/200 mg", times=["08:00"],
                            prescribed_by="dr")
    db.add(medicine)
    db.flush()
    db.add(DoseEvent(patient_id=patient.id, medicine_id=medicine.id, taken_at=START + timedelta(minutes=10)))
    db.commit()
    events = events_for(db, patient, Span(START, 2))
    assert events[["kind", "ledd", "source", "time_s"]].to_dict("records") == [
        {"kind": "dose", "ledd": 150.0, "source": "on_time", "time_s": 600.0}]   # 200 mg CR x 0.75


# ---- the real v1, when it's on this machine ----------------------------------------------------------

@pytest.mark.skipif(not os.environ.get("V1_BUNDLE"),
                    reason="set V1_BUNDLE to v1's bundle folder (and MODEL_HARNET_HUB)")
def test_v1_scores_live_watch_data(client, db, patient):
    from model_pipeline.models import registry

    model = registry.load(os.path.join(os.environ["V1_BUNDLE"], "model"))
    for hour in range(2):
        upload(client, START + timedelta(hours=hour), 600, seed=hour)
    summary = score_all(db, released(model), START + timedelta(hours=3))
    stored = db.query(Prediction).filter_by(patient_id=patient.id, source="server").all()
    assert summary["hours"] == 2 and all(0 <= p_off(p) <= 1 for p in stored)


# ---- monitoring: the server's score, where an hour has one ---------------------------------------

def test_the_portal_uses_the_servers_score_over_the_phones(db, patient):
    from app.model_metrics import off_risk
    from app.routers.staff_live import scored_hours
    from app.scoring.outputs import server_output

    hour = START
    phone = Prediction(patient_id=patient.id, client_id="phone-1", model_id="parkinsons-risk-demo-v2",
                       hour_start=hour, made_at=hour + timedelta(hours=2), source="phone", output=[0.9], payload={})
    awake = {"state_now": [0.2, 0.2, 0.2, 0.2, 0.1, 0.05, 0.05], "sleep_now": [0.8, 0.2], "tremor_now": [1, 0, 0]}
    server = Prediction(patient_id=patient.id, client_id="server-1", model_id="parkinsons-risk-v1", hour_start=hour,
                        made_at=hour + timedelta(hours=1), source="server", output=server_output(awake), payload={})
    db.add_all([phone, server])
    db.commit()

    [(scored_hour, risk)] = scored_hours(db, patient.id, hour, hour + timedelta(hours=1))
    assert scored_hour == hour and risk == pytest.approx(0.6 * 0.8)          # P(OFF | awake) x P(awake)
    assert off_risk(server) == pytest.approx(0.48)


def test_an_hour_the_model_thinks_asleep_is_never_off():
    from app.model_metrics import off_risk
    from app.scoring.outputs import server_output

    asleep = {"state_now": [0.5, 0.3, 0.1, 0.1, 0, 0, 0], "sleep_now": [0.05, 0.95], "tremor_now": [1, 0, 0]}
    prediction = Prediction(source="server", output=server_output(asleep))
    assert off_risk(prediction) < 0.05                                       # 0.9 x 0.05
    assert off_risk(Prediction(source="server", output=server_output(None))) is None   # no worn window


# ---- drift: P(OFF) unlike training's, three nights in a row ----------------------------------------

def reference(low_off=True):
    """A training P(OFF) mostly in the low bands (as a bundle's stats.json has it)."""
    counts = [400, 300, 150, 80, 40, 20, 5, 3, 1, 1] if low_off else [1] * 10
    return {"prediction_reference": {"output": "p_off", "label": "state_now", "hours": sum(counts),
                                     "bands": [round(i / 10, 1) for i in range(11)], "counts": counts}}


def like_training(n, seed=0):
    """n P(OFF) values spread as the reference's training hours are."""
    counts = np.array(reference()["prediction_reference"]["counts"], dtype=float)
    rng = np.random.default_rng(seed)
    bands = rng.choice(10, size=n, p=counts / counts.sum())
    return (bands + rng.random(n)) / 10


def store_night(db, patients, night_start, p_off_value, hours=48):
    """hours half-hours of server predictions for each patient, within the night (48 = all of it).
    p_off_value: one P(OFF) for every hour, or "training" for the reference's own spread."""
    from app.scoring.outputs import server_output

    n = hours * len(patients)
    values = like_training(n) if p_off_value == "training" else [p_off_value] * n
    for k, patient in enumerate(patients):
        for h in range(hours):
            value = float(values[k * hours + h])
            state = [value / 3] * 3 + [(1 - value) / 4] * 4
            when = night_start + timedelta(minutes=30 * h)
            db.add(Prediction(patient_id=patient.id, client_id=f"server-{patient.id}-{when:%Y%m%dT%H%M}",
                              model_id="parkinsons-risk-v1", hour_start=when, source="server", made_at=when,
                              output=server_output({"state_now": state, "sleep_now": [1, 0], "tremor_now": [1, 0, 0]}),
                              payload={}))
    db.commit()


@pytest.fixture
def five_patients(db):
    from tests.test_patient_app import make_patient
    return [make_patient(db, conditions=["parkinsons"])[0] for _ in range(5)]


def drift_model():
    return ReleasedModel(version=1, model_id="parkinsons-risk-v1", candidate="window_logistic", model=StandIn(),
                         stats=reference())


def test_three_nights_of_drift_write_one_report(db, five_patients, tmp_path, monkeypatch):
    from app.scoring import drift
    monkeypatch.setattr(drift.settings, "drift_reports", str(tmp_path))
    night0 = datetime(2026, 11, 10, tzinfo=UTC)
    results = []
    for i in range(3):
        store_night(db, five_patients, night0 + timedelta(days=i), p_off_value=0.85)   # far above training's
        results.append(drift.check(db, drift_model(), (night0 + timedelta(days=i)).date()))

    assert all(r["psi"] > drift.PSI_LIMIT for r in results)
    assert [r["report"] is not None for r in results] == [False, False, True]
    report = json.loads(open(results[2]["report"], encoding="utf-8").read())
    assert report["candidate"] == "window_logistic" and len(report["nights"]) == 3


def test_a_normal_night_between_resets_the_count(db, five_patients, tmp_path, monkeypatch):
    from app.scoring import drift
    monkeypatch.setattr(drift.settings, "drift_reports", str(tmp_path))
    night0 = datetime(2026, 11, 10, tzinfo=UTC)
    for i, value in enumerate([0.85, "training", 0.85]):                              # night 2 looks like training
        store_night(db, five_patients, night0 + timedelta(days=i), p_off_value=value)
        result = drift.check(db, drift_model(), (night0 + timedelta(days=i)).date())
    assert result["report"] is None


def test_too_few_patients_is_never_drift(db, five_patients, tmp_path, monkeypatch):
    from app.scoring import drift
    monkeypatch.setattr(drift.settings, "drift_reports", str(tmp_path))
    night0 = datetime(2026, 11, 10, tzinfo=UTC)
    for i in range(3):
        store_night(db, five_patients[:4], night0 + timedelta(days=i), p_off_value=0.85)
        result = drift.check(db, drift_model(), (night0 + timedelta(days=i)).date())
    assert result["psi"] is None and result["report"] is None                         # judged with 5+ patients only


def test_a_release_without_a_reference_isnt_checked(db):
    from app.scoring import drift
    released = ReleasedModel(version=1, model_id="parkinsons-risk-v1", candidate="window_logistic", model=StandIn(),
                             stats={})
    assert drift.check(db, released, datetime(2026, 11, 10).date()) == {"psi": None, "hours": 0, "report": None}
