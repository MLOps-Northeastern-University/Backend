"""The scoring pace (app/scoring/pace.py), its internal calls (app/routers/internal.py, checked by
app/internal_auth.py), the Cloud Tasks queue (app/cloud_tasks.py) and Live mode in the care plan."""
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from app import cloud_tasks, internal_auth
from app.config import settings
from app.engine import EngineError
from app.models import Prediction
from app.routers import internal
from app.scoring.pace import is_due, pace_of
from tests.portal_helpers import DOCTOR, PHONE, enrolled_patient
from tests.test_engine_scoring import FakeEngine, wrist_hour
from tests.test_patient_app import enrolled

API = "https://api-abc.a.run.app"
CALLER = "backend-scheduler@team.iam.gserviceaccount.com"
GOOD = {"Authorization": "Bearer good-token"}


def at(minute, hour=12):
    return datetime(2026, 11, 2, hour, minute, tzinfo=UTC)


@pytest.mark.parametrize("pace, due_minutes", [
    (60, [16]), (30, [16, 46]), (10, [6, 16, 26, 36, 46, 56]), (1, list(range(60))),
])
def test_slots_fall_on_the_same_minutes_every_hour_from_16(pace, due_minutes):
    for hour in (0, 13):
        assert [m for m in range(60) if is_due(pace, at(m, hour))] == due_minutes


@pytest.fixture
def internal_calls(monkeypatch):
    """Internal calls on, with a stand-in for Google's token check."""
    monkeypatch.setattr(settings, "internal_url", API)
    monkeypatch.setattr(settings, "internal_caller", CALLER)

    def verify(token, audience):
        if token == "good-token" and audience == API:
            return {"email": CALLER, "email_verified": True}
        if token == "other-account":
            return {"email": "someone@else.iam.gserviceaccount.com", "email_verified": True}
        raise ValueError("bad token")

    monkeypatch.setattr(internal_auth, "verify_google_token", verify)


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(internal, "engine_client", lambda: fake)
    return fake


@pytest.fixture
def patient(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    patient.affected_side, patient.dbs = "left", False
    db.commit()
    return patient


def test_only_the_scheduler_account_gets_in(client, internal_calls, engine, monkeypatch):
    path = "/internal/scoring/dispatch"
    assert client.post(path).status_code == 401
    assert client.post(path, headers={"Authorization": "Bearer forged"}).status_code == 401
    assert client.post(path, headers={"Authorization": "Bearer other-account"}).status_code == 403
    assert client.post(path, headers=GOOD).status_code == 200
    # Turned off, nothing gets in, even with a good token.
    monkeypatch.setattr(settings, "internal_caller", None)
    assert client.post(path, headers=GOOD).status_code == 403


def test_the_internal_calls_are_not_in_the_api_docs(client):
    assert not [p for p in client.get("/openapi.json").json()["paths"] if p.startswith("/internal")]


def test_without_a_queue_the_dispatch_scores_the_patients_due(client, db, patient, internal_calls, engine,
                                                             monkeypatch):
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    wrist_hour(db, patient, now.replace(minute=0))                        # the hour so far has data
    monkeypatch.setattr(internal, "utc_now", lambda: now)

    patient.enrollment.scoring_pace_minutes = 1
    db.commit()
    response = client.post("/internal/scoring/dispatch", headers=GOOD).json()

    assert response == {"due": 1, "hours": 1, "failed": 0}
    assert engine.calls[0][2] == [now.replace(minute=0)]                     # the hour so far
    db.expire_all()
    assert db.scalars(select(Prediction)).one().hour_start == now.replace(minute=0)


def test_a_patient_not_due_this_minute_waits(client, db, patient, internal_calls, engine, monkeypatch):
    monkeypatch.setattr(internal, "utc_now", lambda: at(17))
    assert pace_of(patient) == 60
    assert client.post("/internal/scoring/dispatch", headers=GOOD).json()["due"] == 0
    assert engine.calls == []


def test_with_a_queue_each_patient_due_is_one_task_a_minute(client, db, patient, internal_calls, engine,
                                                          monkeypatch):
    monkeypatch.setattr(settings, "scoring_queue", "projects/p/locations/us-central1/queues/scoring")
    monkeypatch.setattr(internal, "utc_now", lambda: at(16))
    queued = []
    monkeypatch.setattr(internal, "enqueue", lambda name, path: queued.append((name, path)) or len(queued) == 1)

    first = client.post("/internal/scoring/dispatch", headers=GOOD).json()
    again = client.post("/internal/scoring/dispatch", headers=GOOD).json()        # the same minute

    minute = int(at(16).timestamp() // 60)
    assert queued[0] == (f"score-{patient.id}-{minute}", f"/internal/scoring/patients/{patient.id}")
    assert (first["queued"], again["queued"]) == (1, 0)                  # Cloud Tasks refused the second
    assert engine.calls == []                                            # the tasks score, not the dispatch


def test_a_task_scores_its_patient_and_asks_again_when_the_engine_fails(client, db, patient, internal_calls,
                                                                       engine, monkeypatch):
    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    wrist_hour(db, patient, hour - timedelta(hours=1))
    path = f"/internal/scoring/patients/{patient.id}"

    assert client.post(path, headers=GOOD).json() == {"hours": 1}
    wrist_hour(db, patient, hour - timedelta(hours=2))                     # something left to score
    engine.fail = "503: no model loaded"
    assert client.post(path, headers=GOOD).status_code == 503              # Cloud Tasks tries again
    engine.fail, engine.refuse = None, "the patient's affected side isn't set"
    assert client.post(path, headers=GOOD).json()["skipped"] == "the patient's affected side isn't set"


def test_a_task_for_a_patient_no_longer_monitored_does_nothing(client, db, patient, internal_calls, engine):
    patient.enrollment.status = "ended"
    db.commit()
    assert client.post(f"/internal/scoring/patients/{patient.id}", headers=GOOD).json()["hours"] == 0
    assert engine.calls == []


def test_the_dispatch_without_an_engine_does_nothing(client, internal_calls, monkeypatch):
    monkeypatch.setattr(internal, "engine_client", lambda: None)
    assert client.post("/internal/scoring/dispatch", headers=GOOD).json()["due"] == 0


def test_a_failing_engine_during_an_inline_dispatch_is_counted(client, db, patient, internal_calls, monkeypatch):
    class Down(FakeEngine):
        def model(self):
            raise EngineError("down")

    monkeypatch.setattr(internal, "engine_client", lambda: Down())
    monkeypatch.setattr(internal, "utc_now", lambda: at(16))
    assert client.post("/internal/scoring/dispatch", headers=GOOD).json()["failed"] == 1


# ---- Cloud Tasks ------------------------------------------------------------------------------------

class FakeSession:
    def __init__(self, status):
        self.status, self.sent = status, []

    def post(self, url, json, timeout):
        self.sent.append((url, json))
        return type("R", (), {"status_code": self.status, "text": "x"})()


def test_a_task_calls_the_api_back_with_a_token_for_the_scheduler_account(monkeypatch):
    queue = "projects/p/locations/us-central1/queues/scoring"
    monkeypatch.setattr(settings, "scoring_queue", queue)
    monkeypatch.setattr(settings, "internal_url", API)
    monkeypatch.setattr(settings, "internal_caller", CALLER)
    session = FakeSession(200)

    assert cloud_tasks.enqueue("score-p-1", "/internal/scoring/patients/p", session=session)
    url, body = session.sent[0]
    assert url == f"https://cloudtasks.googleapis.com/v2/{queue}/tasks"
    assert body["task"]["name"] == f"{queue}/tasks/score-p-1"
    assert body["task"]["httpRequest"] == {
        "httpMethod": "POST", "url": f"{API}/internal/scoring/patients/p",
        "oidcToken": {"serviceAccountEmail": CALLER, "audience": API}}
    assert cloud_tasks.enqueue("score-p-1", "/x", session=FakeSession(409)) is False      # queued already
    with pytest.raises(cloud_tasks.TaskError):
        cloud_tasks.enqueue("score-p-1", "/x", session=FakeSession(403))


# ---- Live mode ---------------------------------------------------------------------------------------

def test_live_mode_sets_a_chunk_and_a_score_a_minute_and_back(client, db, dev_auth):
    patient_id = enrolled_patient(client)
    on = client.put(f"/v1/staff/patients/{patient_id}/live", json={"on": True}, headers=DOCTOR)

    assert on.status_code == 200
    assert (on.json()["live"], on.json()["scoring_pace_minutes"]) == (True, 1)
    watch = client.get("/v1/me/care-plan", headers=PHONE).json()["settings"]["watch"]
    assert watch["chunk_minutes"] == 1                                      # what the phone reads
    assert client.get(f"/v1/staff/patients/{patient_id}/care-plan", headers=DOCTOR).json()["live"] is True

    off = client.put(f"/v1/staff/patients/{patient_id}/live", json={"on": False}, headers=DOCTOR).json()
    assert (off["live"], off["scoring_pace_minutes"]) == (False, 60)
    assert client.get("/v1/me/care-plan", headers=PHONE).json()["settings"]["watch"]["chunk_minutes"] == 10


def test_live_mode_is_for_parkinsons_patients_and_staff(client, db, dev_auth):
    other = enrolled_patient(client, conditions=["heart_failure"])
    assert client.put(f"/v1/staff/patients/{other}/live", json={"on": True}, headers=DOCTOR).status_code == 409
    assert client.put(f"/v1/staff/patients/{other}/live", json={"on": True}, headers=PHONE).status_code == 403


def test_the_pace_must_divide_the_hour(monkeypatch):
    from app.config import Settings

    with pytest.raises(ValueError, match="divide the hour"):
        Settings(scoring_pace_minutes=7)


def test_cloud_tasks_out_of_reach_is_one_patients_failure(monkeypatch):
    monkeypatch.setattr(settings, "scoring_queue", "projects/p/locations/us-central1/queues/scoring")
    monkeypatch.setattr(settings, "internal_url", API)
    monkeypatch.setattr(settings, "internal_caller", CALLER)

    class Down:
        def post(self, *args, **kwargs):
            raise ConnectionError("no route")

    with pytest.raises(cloud_tasks.TaskError, match="couldn't reach"):
        cloud_tasks.enqueue("score-p-1", "/x", session=Down())


def test_an_older_env_file_still_starts(tmp_path):
    from app.config import Settings

    env = tmp_path / ".env"
    env.write_text("DATABASE_URL=postgresql+psycopg://x:y@localhost/z\nSECRET_KEY=s\n"
                   "MLMODEL_DIR=../MLModel\nHARNET_DIR=gs://b/harnet10\nSCORING_CACHE_DIR=.c\n")
    loaded = Settings(_env_file=str(env))                 # no ValidationError for the three old names
    assert not hasattr(loaded, "mlmodel_dir") and not hasattr(loaded, "harnet_dir")
