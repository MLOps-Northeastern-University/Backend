"""Scoring through the inference engine: its client (app/engine.py), which hours are asked for, and
how its answers are stored (app/scoring/engine_scores.py). The engine itself is MLModel's, tested
there; here a stand-in answers as it does."""
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from sqlalchemy import select

from app.engine import EngineClient, EngineError, EngineRefused
from app.model_metrics import phone_predictions
from app.models import Prediction, WristHour
from app.scoring import drift
from app.scoring.engine_scores import batches, hours_to_score, save_scores, score_all, score_patient
from tests.test_patient_app import enrolled

H = timedelta(hours=1)
NOW = datetime(2026, 11, 2, 12, 40, tzinfo=UTC)          # 12:40: hour 11 is final (ended + 15 min)
URL = "https://engine-abc.a.run.app"


# ---- the client ------------------------------------------------------------------------------------

def client_with(handler, **kwargs):
    tokens = []

    def token(audience):
        tokens.append(audience)
        return f"token-{len(tokens)}"

    engine = EngineClient(URL, backoff_s=0, http=httpx.Client(transport=httpx.MockTransport(handler)),
                          token_source=token, **kwargs)
    return engine, tokens


def test_each_call_carries_an_id_token_for_the_engine():
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"model_id": "m-v1"})

    engine, tokens = client_with(handler)
    engine.model()
    engine.model()
    assert tokens == [URL] and seen == ["Bearer token-1", "Bearer token-1"]      # made once, reused


def test_an_engine_on_a_laptop_needs_no_token():
    def handler(request):
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"model_id": "m-v1"})

    engine = EngineClient("http://localhost:8080", http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert engine.model() == {"model_id": "m-v1"}


def test_a_starting_engine_is_tried_again_and_a_refusal_is_not():
    answers = [httpx.Response(503, json={"detail": "no model loaded"}), httpx.ConnectError("cold"),
               httpx.Response(200, json={"model_id": "m-v1"})]

    def handler(request):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    engine, _ = client_with(handler)
    assert engine.model() == {"model_id": "m-v1"}

    calls = []

    def refuses(request):
        calls.append(1)
        return httpx.Response(422, json={"detail": "the patient's affected side isn't set"})

    engine, _ = client_with(refuses)
    with pytest.raises(EngineRefused, match="affected side"):
        engine.score("p", None, [NOW])
    assert len(calls) == 1


def test_it_gives_up_after_the_retries_and_gets_a_new_token_when_refused_one():
    def down(request):
        return httpx.Response(503, json={"detail": "no model loaded"})

    engine, _ = client_with(down, retries=2)
    with pytest.raises(EngineError, match="no model loaded"):
        engine.model()

    answers = [httpx.Response(401, text="expired"), httpx.Response(200, json={"model_id": "m-v1"})]
    engine, tokens = client_with(lambda request: answers.pop(0))
    assert engine.model() == {"model_id": "m-v1"} and len(tokens) == 2


def test_a_call_holds_at_most_the_engines_limit():
    engine, _ = client_with(lambda request: httpx.Response(200, json={}))
    with pytest.raises(ValueError, match="at most 72"):
        engine.score("p", "left", [NOW - k * H for k in range(73)])


# ---- which hours ---------------------------------------------------------------------------------

def wrist_hour(db, patient, hour):
    db.add(WristHour(patient_id=patient.id, hour_start=hour, wrist="most_affected", chunk_count=1,
                     valid_seconds=3600, worn_seconds=3600, worn=True, n_gaps=0, n_clipped=0, status="ok",
                     feature_spec_version=1))
    db.commit()


def prediction(db, patient, hour, final, model_id="m-v1", p_off=0.5):
    db.add(Prediction(patient_id=patient.id, client_id=f"server-{model_id}-{hour:%Y%m%dT%H}", model_id=model_id,
                      hour_start=hour, source="server", final=final, made_at=NOW,
                      output={"worn": True, "p_off": p_off}, payload={}))
    db.commit()


@pytest.fixture
def patient(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    patient.affected_side, patient.dbs = "left", False
    db.commit()
    return patient


def test_hours_without_a_final_score_are_asked_for(db, patient):
    eleven, ten, nine = (NOW.replace(minute=0) - k * H for k in (1, 2, 3))
    for hour in (nine, ten, eleven, NOW.replace(minute=0)):
        wrist_hour(db, patient, hour)
    prediction(db, patient, nine, final=True)
    prediction(db, patient, ten, final=False)                        # only the hour so far: again

    assert hours_to_score(db, patient, "m-v1", NOW) == [ten, eleven]
    assert hours_to_score(db, patient, "m-v2", NOW) == [nine, ten, eleven]          # a new release
    assert hours_to_score(db, patient, "m-v1", NOW, so_far=True) == [ten, eleven, NOW.replace(minute=0)]
    # At 12:10 hour 11 is still in its grace minutes: not final yet, so only with so_far.
    early = NOW.replace(minute=10)
    assert hours_to_score(db, patient, "m-v1", early) == [ten]
    assert hours_to_score(db, patient, "m-v1", early, so_far=True) == [ten, eleven, NOW.replace(minute=0)]


def test_far_apart_hours_go_in_separate_calls():
    start = datetime(2026, 11, 1, tzinfo=UTC)
    hours = [start, start + H, start + 71 * H, start + 72 * H, start + 200 * H]
    assert batches(hours) == [[start, start + H, start + 71 * H], [start + 72 * H], [start + 200 * H]]
    assert [len(g) for g in batches([start + k * H for k in range(150)])] == [72, 72, 6]


# ---- storing ---------------------------------------------------------------------------------------

def answer(hours, final, model_id="m-v1", p_off=0.3):
    return {"model_id": model_id, "version": 1, "candidate": "window_logistic",
            "hours": [{"hour": h.isoformat(), "final": final, "worn": True, "worn_windows": 300,
                       "probs": {"state_now": [0.1] * 7}, "p_off": p_off, "p_asleep": 0.1, "p_any_tremor": 0.2}
                      for h in hours]}


def stored(db, patient):
    db.expire_all()
    return db.scalars(select(Prediction).where(Prediction.patient_id == patient.id)).all()


def test_the_hour_so_far_is_replaced_until_its_final_score(db, patient):
    hour = NOW.replace(minute=0)
    save_scores(db, patient, answer([hour], final=False, p_off=0.2), NOW)
    save_scores(db, patient, answer([hour], final=False, p_off=0.4), NOW + timedelta(minutes=1))
    db.commit()
    (row,) = stored(db, patient)
    assert (row.final, row.output["p_off"], row.client_id) == (False, 0.4, f"server-m-v1-{hour:%Y%m%dT%H}")

    save_scores(db, patient, answer([hour], final=True, p_off=0.6), NOW + H)
    save_scores(db, patient, answer([hour], final=False, p_off=0.9), NOW + H)        # late, and not final
    db.commit()
    (row,) = stored(db, patient)
    assert (row.final, row.output["p_off"]) == (True, 0.6)
    assert row.output == {"worn": True, "probs": {"state_now": [0.1] * 7}, "p_off": 0.6, "p_asleep": 0.1,
                          "p_any_tremor": 0.2}
    assert row.payload["scored_by"] == "engine" and row.payload["worn_windows"] == 300


def test_an_hour_not_worn_is_stored_without_values(db, patient):
    hour = NOW.replace(minute=0) - H
    save_scores(db, patient, {"model_id": "m-v1", "version": 1, "candidate": "c",
                              "hours": [{"hour": hour.isoformat(), "final": True, "worn": False,
                                         "worn_windows": 0, "probs": None}]}, NOW)
    db.commit()
    assert stored(db, patient)[0].output == {"worn": False}


class FakeEngine:
    def __init__(self, model_id="m-v1", refuse=None, fail=None, needs=("windows",)):
        self.model_id, self.refuse, self.fail, self.calls = model_id, refuse, fail, []
        self.needs, self.contexts = list(needs), []

    def model(self):
        return {"model_id": "m-v1", "needs": self.needs}

    def score(self, patient_id, side, hours, context=None):
        self.calls.append((patient_id, side, hours))
        self.contexts.append(context)
        if self.refuse:
            raise EngineRefused(self.refuse)
        if self.fail:
            raise EngineError(self.fail)
        return answer(hours, final=True, model_id=self.model_id)


def test_score_all_asks_the_engine_and_stores_its_hours(db, patient):
    for k in (1, 2):
        wrist_hour(db, patient, NOW.replace(minute=0) - k * H)
    engine = FakeEngine()

    summary = score_all(db, engine, NOW)

    assert (summary["hours"], summary["patients"], summary["failed"]) == (2, 1, {})
    assert engine.calls == [(patient.id, "left", [NOW.replace(minute=0) - 2 * H, NOW.replace(minute=0) - H])]
    assert len(stored(db, patient)) == 2
    assert score_all(db, engine, NOW)["hours"] == 0                       # nothing left for this model


def test_a_refusal_skips_the_patient_and_a_failure_is_reported(db, patient):
    wrist_hour(db, patient, NOW.replace(minute=0) - H)
    skipped = score_all(db, FakeEngine(refuse="the patient's affected side isn't set"), NOW)
    failed = score_all(db, FakeEngine(fail="503: no model loaded"), NOW)
    assert list(skipped["skipped"].values()) == ["the patient's affected side isn't set"]
    assert list(failed["failed"].values()) == ["503: no model loaded"]
    assert stored(db, patient) == []


def test_hours_go_under_the_model_that_scored_them(db, patient):
    """The engine moved to a new version between model() and score(): its scores say so."""
    wrist_hour(db, patient, NOW.replace(minute=0) - H)
    score_patient(db, patient, FakeEngine(model_id="m-v2"), "m-v1", NOW)
    assert [p.model_id for p in stored(db, patient)] == ["m-v2"]


# ---- final scores only, where they're counted ----------------------------------------------------------

def test_metrics_and_drift_count_only_final_scores(db, patient):
    night = date(2026, 11, 2)
    first = datetime.combine(night, datetime.min.time(), UTC)
    prediction(db, patient, first + H, final=True, p_off=0.7)
    prediction(db, patient, first + 2 * H, final=False, p_off=0.1)

    counted = phone_predictions(db, first, first + 24 * H)["m-v1"]
    assert [p.output["p_off"] for p in counted] == [0.7]
    values, patients = drift.night_p_off(db, "m-v1", night)
    assert values.tolist() == [0.7] and patients == 1


# ---- late chunks ---------------------------------------------------------------------------------------

def test_a_late_chunk_sends_its_hours_back_to_be_scored(client, db, patient, monkeypatch):
    from app.config import settings
    from tests.test_scoring import upload

    monkeypatch.setattr(settings, "engine_url", URL)
    nine = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - 6 * H     # within the lookback
    for hour in (nine, nine + H, nine + 2 * H):
        prediction(db, patient, hour, final=True)
    db.add(Prediction(patient_id=patient.id, client_id="phone-1", model_id="m-v1", hour_start=nine + H,
                      source="phone", output=[0.4], payload={}))
    db.commit()

    upload(client, nine + H + timedelta(minutes=50), 600)                # 10:50 to 11:00, after both were scored

    db.expire_all()
    final = {(p.source, p.hour_start): p.final for p in db.scalars(select(Prediction))}
    assert final == {("server", nine): True, ("server", nine + H): False, ("server", nine + 2 * H): True,
                     ("phone", nine + H): True}
    assert nine + H in hours_to_score(db, patient, "m-v1", datetime.now(UTC))


def test_without_the_engine_a_late_chunk_changes_no_score(client, db, patient, monkeypatch):
    from app.config import settings
    from tests.test_scoring import upload

    monkeypatch.setattr(settings, "engine_url", None)
    nine = datetime(2026, 11, 2, 9, tzinfo=UTC)
    prediction(db, patient, nine, final=True)
    upload(client, nine + timedelta(minutes=20), 600)
    db.expire_all()
    assert db.scalars(select(Prediction)).one().final is True


def test_a_late_chunk_leaves_hours_past_the_lookback_final(client, db, patient, monkeypatch):
    """They'd never be asked for again, so they'd stay provisional for good: they keep their final score."""
    from app.config import settings
    from tests.test_scoring import upload

    monkeypatch.setattr(settings, "engine_url", URL)
    old = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=60)
    prediction(db, patient, old, final=True)
    upload(client, old + timedelta(minutes=20), 600)
    db.expire_all()
    assert db.scalars(select(Prediction)).one().final is True


def test_the_nightly_sync_sends_hours_scored_without_a_chunk_back(client, db, patient, tmp_path, monkeypatch):
    """At the switch to the engine, recent chunks are only in the database: an hour scored before the
    sync copied them is scored again once they're in the bucket."""
    from app.chunk_copies import ChunkCopies, sync
    from app.config import settings
    from tests.test_scoring import upload

    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=3)
    monkeypatch.setattr(settings, "watch_chunks", None)
    monkeypatch.setattr(settings, "engine_url", None)
    upload(client, hour + timedelta(minutes=10), 600)                  # stored, not copied
    prediction(db, patient, hour, final=True)                          # scored without it
    monkeypatch.setattr(settings, "engine_url", URL)

    assert sync(db, ChunkCopies(str(tmp_path / "chunks"))) == 1
    db.commit()
    db.expire_all()
    assert db.scalars(select(Prediction)).one().final is False


def test_an_hours_windows_are_stored_with_it(db, patient):
    hour = NOW.replace(minute=0) - H
    scored = answer([hour], final=True)
    scored["hours"][0]["windows"] = {"t": [0.0, 10.0], "p_off": [0.2, 0.4], "p_asleep": [0.0, 0.1]}
    save_scores(db, patient, scored, NOW)
    db.commit()
    assert stored(db, patient)[0].output["windows"] == {"t": [0.0, 10.0], "p_off": [0.2, 0.4], "p_asleep": [0.0, 0.1]}


# ---- a model that reads doses and check-ins --------------------------------------------------------------

def test_a_model_reading_events_gets_doses_check_ins_and_dbs_and_one_that_doesnt_gets_none(db, patient):
    from app.models import DoseEvent, Prescription, QuestionnaireResponse

    eleven = NOW.replace(minute=0) - H
    wrist_hour(db, patient, eleven)
    sinemet = Prescription(patient_id=patient.id, name="Sinemet", dose="25/100 mg", times=["08:00"],
                           prescribed_by="dr")
    db.add(sinemet)
    db.flush()
    db.add_all([
        DoseEvent(patient_id=patient.id, client_id="d1", medicine_id=sinemet.id, status="taken",
                  taken_at=eleven - timedelta(minutes=40)),
        DoseEvent(patient_id=patient.id, client_id="d2", medicine_id=sinemet.id, status="skipped"),
        DoseEvent(patient_id=patient.id, client_id="d3", medicine_id=sinemet.id, status="taken",
                  taken_at=eleven - timedelta(hours=6)),                            # before the context
        QuestionnaireResponse(patient_id=patient.id, client_id="c1", condition="parkinsons", pack_version=1,
                              answered_at=eleven - timedelta(minutes=10), period_start=eleven - H,
                              answers={"kinesia": "Discomforting akinesia (stiff and slow)", "tremor": "Slight"},
                              trigger="prompt"),
    ])
    patient.dbs = True
    db.commit()

    plain = FakeEngine()
    score_all(db, plain, NOW)
    assert plain.contexts == [None]

    db.query(Prediction).delete()
    db.commit()
    reads = FakeEngine(needs=("windows", "events", "patients"))
    score_all(db, reads, NOW)
    [context] = reads.contexts
    assert context["dbs"] is True
    assert context["doses"] == [{"taken_at": (eleven - timedelta(minutes=40)).isoformat(), "name": "Sinemet",
                                 "dose": "25/100 mg"}]
    assert context["check_ins"] == [{"answered_at": (eleven - timedelta(minutes=10)).isoformat(), "kinesia": -2,
                                     "tremor": 1}]


def test_the_client_sends_the_context_only_when_given():
    bodies = []

    def handler(request):
        import json
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"model_id": "m-v1", "version": 1, "candidate": "c", "hours": []})

    engine, _ = client_with(handler)
    hour = NOW.replace(minute=0) - H
    engine.score("p1", "left", [hour])
    engine.score("p1", "left", [hour], {"dbs": None, "doses": [], "check_ins": []})
    assert set(bodies[0]) == {"patient", "hours"} and bodies[0]["patient"] == {"id": "p1", "affected_side": "left"}
    assert bodies[1]["patient"]["dbs"] is None and bodies[1]["doses"] == [] and bodies[1]["check_ins"] == []

