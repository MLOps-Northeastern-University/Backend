"""The admin area's Monitoring page (app/routers/monitoring.py) and the system alerts it shows
(app/system_alerts.py, the /internal/alerts feed, the drift check's own alert)."""
import base64
import json
from datetime import date, timedelta
from uuid import UUID

import pytest

from app import internal_auth
from app.config import settings
from app.models import AuditEntry, ModelMetric, Prediction, SystemAlert, utc_now
from app.routers import monitoring
from app.scoring import drift, release
from app.scoring.release import Release
from tests.portal_helpers import ADMIN, DOCTOR, NURSE, enrolled_patient

API = "https://api.example.run.app"
CALLER = "backend-scheduler@project.iam.gserviceaccount.com"
GOOD = {"Authorization": "Bearer good-token"}
MODEL = "parkinsons-risk-v1"
REFERENCE = {"output": "p_off", "label": "state_now", "hours": 100, "bands": [0, 0.25, 0.5, 0.75, 1.0],
             "counts": [40, 30, 20, 10]}


@pytest.fixture(autouse=True)
def _dev_auth(dev_auth):
    pass


@pytest.fixture
def internal_calls(monkeypatch):
    monkeypatch.setattr(settings, "internal_url", API)
    monkeypatch.setattr(settings, "internal_caller", CALLER)

    def verify(token, audience):
        if token == "good-token" and audience == API:
            return {"email": CALLER, "email_verified": True}
        raise ValueError("bad token")

    monkeypatch.setattr(internal_auth, "verify_google_token", verify)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A local registry with v1 (active, no drift reference, a failed bias check) and v2."""
    family = tmp_path / "parkinsons-risk"

    def version(n, candidate, metrics, bias_checks, stats):
        folder = family / f"v{n}"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({
            "family": "parkinsons-risk", "candidate": candidate, "model_id": f"parkinsons-risk-v{n}",
            "mlflow_run_id": f"run{n}", "split_hash": "1c7775ff55edc721", "runs_on": "server", "version": n}))
        (folder / "metrics.json").write_text(json.dumps(metrics))
        (folder / "bias.json").write_text(json.dumps({"candidates": {candidate: {"passed": not any(
            c["status"] == "fail" for c in bias_checks), "judged": len(bias_checks), "checks": bias_checks}}}))
        (folder / "stats.json").write_text(json.dumps(stats))

    version(1, "window_logistic",
            {"test/state_now/off_auc_within": 0.574, "test/sleep_now/asleep_auc": 0.935, "test/state_now/hours": 1116},
            [{"label": "state_now", "metric": "off_auc", "column": "sex", "gap": 0.09, "max_gap": 0.15,
              "worst_group": "male", "status": "pass"},
             {"label": "sleep_now", "metric": "asleep_auc", "column": "dbs", "gap": 0.2, "max_gap": 0.15,
              "worst_group": "yes", "status": "fail"}],
            {"rows": 10})
    version(2, "motor_causal_transformer", {"test/state_now/off_auc_per_patient": 0.68, "test/overall/rank_score": 0.12}, [],
            {"rows": 10, "prediction_reference": REFERENCE})
    (family / "active.json").write_text(json.dumps({"version": 1}))
    monkeypatch.setattr(settings, "model_registry", str(tmp_path))
    release._release.cache_clear()
    yield family
    release._release.cache_clear()


def push(client, body: dict):
    data = base64.b64encode(json.dumps(body).encode()).decode()
    return client.post("/internal/alerts", json={"message": {"data": data, "messageId": "1"}, "subscription": "s"},
                       headers=GOOD)


def incident(state="open", ended=None):
    return {"incident": {"incident_id": "0.abc123", "policy_name": "A Backend job failed", "state": state,
                         "condition_name": "A job's run failed", "resource_display_name": "score-hours",
                         "started_at": 1796088120, "ended_at": ended, "url": "https://console.cloud.google.com/x",
                         "severity": "Error", "summary": "score-hours failed"}, "version": "1.2"}


# ---------- who gets in ----------

def test_only_admins_see_monitoring(client, registry):
    for path in ("status", "metrics", "alerts", "releases", "scoring", "drift-reports"):
        assert client.get(f"/v1/admin/monitoring/{path}", headers=ADMIN).status_code == 200, path
        for staff in (NURSE, DOCTOR):
            assert client.get(f"/v1/admin/monitoring/{path}", headers=staff).status_code == 403, path


def test_the_alert_feed_takes_only_the_scheduler_account(client, internal_calls):
    assert client.post("/internal/alerts", json={}).status_code == 401
    assert client.post("/internal/alerts", json={}, headers={"Authorization": "Bearer forged"}).status_code == 401


# ---------- the alert feed ----------

def test_an_incident_opens_one_alert_and_its_close_closes_it(client, db, internal_calls):
    assert push(client, incident()).json() == {"stored": True, "key": "monitoring:0.abc123", "state": "open"}
    assert push(client, incident()).json()["state"] == "open"          # Pub/Sub may push twice
    alerts = client.get("/v1/admin/monitoring/alerts", headers=ADMIN).json()
    assert alerts["open"] == 1 and len(alerts["alerts"]) == 1
    alert = alerts["alerts"][0]
    assert (alert["source"], alert["title"], alert["severity"]) == ("monitoring", "A Backend job failed", "critical")
    assert alert["detail"] == "A job's run failed · score-hours"
    assert alert["opened_at"].startswith("2026-12-01T01:22")

    assert push(client, incident("closed", ended=1796095200)).json()["state"] == "closed"
    alerts = client.get("/v1/admin/monitoring/alerts", headers=ADMIN).json()
    assert alerts["open"] == 0 and alerts["alerts"][0]["closed_at"] is not None
    assert db.query(SystemAlert).count() == 1


def test_a_ci_alert_is_kept_and_an_unreadable_message_is_dropped(client, internal_calls):
    body = {"alert": {"key": "model-run-123", "title": "Model run: candidate failed its gates",
                      "detail": "OFF within-patient AUC 0.68 < 0.70", "severity": "warning",
                      "url": "https://github.com/x/actions/runs/123"}}
    assert push(client, body).json()["key"] == "ci:model-run-123"
    assert push(client, {"something": "else"}).json()["stored"] is False
    garbage = client.post("/internal/alerts", json={"message": {"data": "not base64!"}}, headers=GOOD)
    assert garbage.status_code == 200 and garbage.json()["stored"] is False
    shown = client.get("/v1/admin/monitoring/alerts?source=ci", headers=ADMIN).json()["alerts"]
    assert [a["title"] for a in shown] == ["Model run: candidate failed its gates"]
    # Nothing would ever close a CI alert, so acknowledging it does.
    done = client.post(f"/v1/admin/monitoring/alerts/{shown[0]['id']}/acknowledge", headers=ADMIN).json()
    assert done["state"] == "closed" and done["closed_at"] == done["acknowledged_at"]


def test_acknowledging_keeps_it_open_and_is_audited(client, db, internal_calls):
    push(client, incident())
    alert_id = client.get("/v1/admin/monitoring/alerts", headers=ADMIN).json()["alerts"][0]["id"]
    assert client.post(f"/v1/admin/monitoring/alerts/{alert_id}/acknowledge", headers=NURSE).status_code == 403
    done = client.post(f"/v1/admin/monitoring/alerts/{alert_id}/acknowledge", headers=ADMIN).json()
    assert done["state"] == "open" and done["acknowledged_by"] and done["acknowledged_at"]
    assert db.query(AuditEntry).filter_by(action="system_alert.acknowledged").count() == 1
    status = client.get("/v1/admin/monitoring/status", headers=ADMIN).json()["alerts"]
    assert status == {"open": 1, "acknowledged": 1}
    # It fires again after closing: open again, and no longer acknowledged.
    push(client, incident("closed", ended=1796095200))
    push(client, incident())
    again = client.get("/v1/admin/monitoring/alerts", headers=ADMIN).json()["alerts"][0]
    assert again["state"] == "open" and again["acknowledged_at"] is None
    assert client.post("/v1/admin/monitoring/alerts/00000000-0000-0000-0000-000000000000/acknowledge",
                       headers=ADMIN).status_code == 404


# ---------- the drift check's own alert ----------

def night_psi(db, night, value):
    db.add(ModelMetric(night=night, model_id=MODEL, name=drift.METRIC, slice="all", value=value, count=400))
    db.commit()
    return db.query(ModelMetric).filter_by(night=night, name=drift.METRIC).one()


def test_drift_opens_a_warning_then_a_report_then_closes(db):
    released = Release(version=1, model_id=MODEL, candidate="window_logistic",
                       stats={"prediction_reference": REFERENCE})
    today = date(2026, 12, 1)
    first = night_psi(db, today - timedelta(days=1), 0.3)
    drift.record_alert(db, released, first.night, first, None)
    alert = db.query(SystemAlert).filter_by(key=f"drift:{MODEL}").one()
    assert (alert.state, alert.severity, alert.title) == ("open", "warning", "psi_p_off over 0.25 for 1 night")

    second = night_psi(db, today, 0.32)
    drift.record_alert(db, released, today, second, None)
    db.refresh(alert)
    assert alert.title == "psi_p_off over 0.25 for 2 nights"
    drift.record_alert(db, released, today, second, "gs://bucket/drift/report.json")
    db.refresh(alert)
    assert alert.severity == "critical" and alert.url == "gs://bucket/drift/report.json"

    under = night_psi(db, today + timedelta(days=1), 0.1)
    drift.record_alert(db, released, under.night, under, None)
    db.refresh(alert)
    assert alert.state == "closed"


def test_a_release_without_a_reference_says_drift_isnt_checked(db):
    released = Release(version=1, model_id=MODEL, candidate="window_logistic", stats={})
    drift.record_alert(db, released, date(2026, 12, 1), None, None)
    alert = db.query(SystemAlert).filter_by(key=f"drift-unchecked:{MODEL}").one()
    assert alert.severity == "info" and "isn't checked" in alert.title


# ---------- the page's data ----------

def test_metrics_are_the_released_models_and_the_datas(client, db, registry):
    night = utc_now().date() - timedelta(days=1)
    db.add_all([
        ModelMetric(night=night, model_id=MODEL, name="accuracy", slice="all", value=0.7, count=60),
        ModelMetric(night=night, model_id=MODEL, name="accuracy", slice="sex=female", value=0.72, count=30),
        ModelMetric(night=night, model_id=None, name="worn_hour_share", slice="all", value=0.83, count=200),
        ModelMetric(night=night, model_id="parkinsons-risk-demo-v2", name="accuracy", slice="all", value=0.5, count=9),
        ModelMetric(night=night - timedelta(days=40), model_id=MODEL, name="accuracy", slice="all", value=0.6, count=50),
    ])
    db.commit()
    page = client.get("/v1/admin/monitoring/metrics?nights=30", headers=ADMIN).json()
    assert page["model_id"] == MODEL
    assert sorted((r["name"], r["slice"]) for r in page["rows"]) == [
        ("accuracy", "all"), ("accuracy", "sex=female"), ("worn_hour_share", "all")]


def test_releases_list_every_version_with_its_results(client, registry):
    page = client.get("/v1/admin/monitoring/releases", headers=ADMIN).json()
    assert page["active_version"] == 1 and [r["version"] for r in page["releases"]] == [2, 1]
    v2, v1 = page["releases"]
    assert v1["active"] and not v2["active"]
    # v1 has the old name (_within), read as the new one.
    assert v1["headline"] == {"off_auc_per_patient": 0.574, "asleep_auc": 0.935} and v1["test_hours"] == 1116
    assert v2["headline"] == {"rank_score": 0.12, "off_auc_per_patient": 0.68}
    assert v1["drift_reference"] is False and v2["drift_reference"] is True
    assert v1["bias_passed"] is False and [c["column"] for c in v1["bias_failed"]] == ["dbs"]
    assert v1["mlflow_run_id"] == "run1"


class FakeEngine:
    def __init__(self, found=None, error=None):
        self.found, self.error = found, error

    def status(self):
        if self.error:
            raise self.error
        return self.found


def test_status_shows_the_engine_scoring_and_drift(client, db, registry, monkeypatch):
    monkeypatch.setattr(monitoring, "engine_client", lambda: FakeEngine({
        "ready": True, "model_id": MODEL, "version": 1, "candidate": "window_logistic", "labels": ["state_now"],
        "loaded_at": "2026-12-01T03:15:42Z", "previous_version": None, "last_check": None, "last_error": None}))
    patient_id = UUID(enrolled_patient(client))
    hour = utc_now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    db.add(Prediction(patient_id=patient_id, model_id=MODEL, source="server", hour_start=hour, final=True,
                      output={"p_off": 0.4}, payload={}))
    db.commit()
    page = client.get("/v1/admin/monitoring/status", headers=ADMIN).json()
    assert page["engine"]["ready"] and page["engine"]["version"] == 1
    assert page["scoring"]["hours_last_24h"] == 1 and page["scoring"]["last_scored_at"]
    assert page["drift"]["checked"] is False and page["drift"]["nights_needed"] == 3
    scored = client.get("/v1/admin/monitoring/scoring?hours=6", headers=ADMIN).json()["hours"]
    assert len(scored) == 6 and sum(h["hours_scored"] for h in scored) == 1

    from app.engine import EngineError
    monkeypatch.setattr(monitoring, "engine_client", lambda: FakeEngine(error=EngineError("timed out")))
    engine = client.get("/v1/admin/monitoring/status", headers=ADMIN).json()["engine"]
    assert engine["reachable"] is False and "timed out" in engine["last_error"]
