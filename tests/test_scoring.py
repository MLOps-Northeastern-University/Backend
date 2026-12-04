"""Scoring on the server: what a stored score means to the portal, the nightly drift check on the
released version (app/scoring/drift.py, release.py), and the hourly backstop job. The engine's own
scoring (windows, orientation, the model) is tested in MLModel (Model_Pipeline/tests/serving/), and
the Backend's calls to it in test_engine_scoring.py.
"""
import json
import runpy
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.models import Prediction
from app.scoring.engine_scores import server_output as stored_output
from app.scoring.release import Release, ReleaseError, active_release
from tests.test_patient_app import chunk_body, enrolled

START = datetime(2026, 11, 2, 9, tzinfo=UTC)          # an hour boundary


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


def server_output(probs):
    """What a server prediction stores for an hour with these class probabilities (None: not worn),
    with the summaries the engine works out from them: P(OFF) if awake is the OFF states' (scores -3
    to -1), P(asleep) sleep's second class, P(any tremor) all but tremor's first."""
    if probs is None:
        return stored_output({"worn": False})
    return stored_output({"worn": True, "probs": probs, "p_off": sum(probs["state_now"][:3]),
                          "p_asleep": probs["sleep_now"][1], "p_any_tremor": 1 - probs["tremor_now"][0]})


# ---- monitoring: the server's score, where an hour has one ---------------------------------------

def test_the_portal_uses_the_servers_score_over_the_phones(db, patient):
    from app.model_metrics import off_risk
    from app.routers.staff_live import scored_hours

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
    return Release(version=1, model_id="parkinsons-risk-v1", candidate="window_logistic", stats=reference())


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
    released = Release(version=1, model_id="parkinsons-risk-v1", candidate="window_logistic", stats={})
    assert drift.check(db, released, datetime(2026, 11, 10).date()) == {"psi": None, "hours": 0, "report": None, "psis": {}}


# ---- the released version, read from the registry ------------------------------------------------------

def registry(tmp_path, version=2, stats=True):
    family = tmp_path / "parkinsons-risk"
    (family / f"v{version}").mkdir(parents=True)
    (family / "active.json").write_text(json.dumps({"version": version}))
    (family / f"v{version}" / "manifest.json").write_text(json.dumps(
        {"model_id": f"parkinsons-risk-v{version}", "candidate": "window_logistic"}))
    if stats:
        (family / f"v{version}" / "stats.json").write_text(json.dumps(reference()))
    return tmp_path


def test_the_active_release_is_read_without_its_model(tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "model_registry", str(registry(tmp_path)))

    release = active_release()
    assert (release.version, release.model_id, release.candidate) == (2, "parkinsons-risk-v2", "window_logistic")
    assert release.stats == reference()


def test_a_release_without_stats_has_none_and_no_registry_is_an_error(tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "model_registry", str(registry(tmp_path, version=3, stats=False)))
    assert active_release().stats == {}
    monkeypatch.setattr(settings, "model_registry", str(tmp_path / "nowhere"))
    with pytest.raises(ReleaseError, match="no active version"):
        active_release()


# ---- the hourly backstop ---------------------------------------------------------------------------------

def test_the_backstop_needs_the_engine(monkeypatch, capsys):
    from app.config import settings
    monkeypatch.setattr(settings, "engine_url", None)
    monkeypatch.setattr(sys, "argv", ["score_hours"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("scripts.score_hours", run_name="__main__")
    assert stopped.value.code == 1 and "ENGINE_URL" in capsys.readouterr().err


def test_the_backstop_scores_through_the_engine(db, patient, monkeypatch, capsys):
    from app import engine as engine_module
    from app.config import settings
    from tests.test_engine_scoring import FakeEngine, wrist_hour

    # Two hours back: always ended plus its grace minutes, whatever the minute now
    wrist_hour(db, patient, datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2))
    monkeypatch.setattr(settings, "engine_url", "https://engine-abc.a.run.app")
    monkeypatch.setattr(engine_module, "EngineClient", lambda url: FakeEngine())
    monkeypatch.setattr(sys, "argv", ["score_hours"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("scripts.score_hours", run_name="__main__")
    assert stopped.value.code == 0 and "1 hours for 1 patients" in capsys.readouterr().out


def test_dyskinesia_and_tremor_drift_ask_for_a_retrain_too(db, five_patients, tmp_path, monkeypatch):
    """A release with a reference for each output: P(OFF) as in training, but P(any tremor) is 0 every hour."""
    from app.scoring import drift
    monkeypatch.setattr(drift.settings, "drift_reports", str(tmp_path))
    released = drift_model()
    ref = released.stats["prediction_reference"]
    released.stats["prediction_references"] = {"p_off": ref, "p_dyskinetic": ref, "p_any_tremor": ref}
    night0 = datetime(2026, 11, 10, tzinfo=UTC)
    for i in range(3):
        store_night(db, five_patients, night0 + timedelta(days=i), p_off_value="training")
        result = drift.check(db, released, (night0 + timedelta(days=i)).date())
    assert set(result["psis"]) == {"psi_p_off", "psi_p_dyskinetic", "psi_p_any_tremor"}
    assert result["psis"]["psi_p_off"] < drift.PSI_LIMIT < result["psis"]["psi_p_any_tremor"]
    report = json.loads(open(result["report"], encoding="utf-8").read())
    assert report["metric"] in ("psi_p_any_tremor", "psi_p_dyskinetic") and len(report["nights"]) == 3


def test_an_old_release_checks_p_off_only(db, five_patients, tmp_path, monkeypatch):
    from app.scoring import drift
    monkeypatch.setattr(drift.settings, "drift_reports", str(tmp_path))
    store_night(db, five_patients, datetime(2026, 11, 10, tzinfo=UTC), p_off_value="training")
    result = drift.check(db, drift_model(), datetime(2026, 11, 10).date())
    assert set(result["psis"]) == {"psi_p_off"}
