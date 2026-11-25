"""The admin area (app/routers/admin.py): staff, audit log, phone model rollouts, clinic settings."""
import pytest

from app.models import ModelVersion
from tests.portal_helpers import ADMIN, DOCTOR, NURSE, OTHER_ADMIN, enrolled_patient, new_patient


@pytest.fixture(autouse=True)
def _dev_auth(dev_auth):
    pass


def sign_in_everyone(client):
    """Each sign-in makes the person's staff row, as a first real sign-in does."""
    for headers in (ADMIN, OTHER_ADMIN, DOCTOR, NURSE):
        client.get("/v1/admin/staff", headers=headers)


def uid_of(client, email):
    staff = client.get("/v1/admin/staff", headers=ADMIN).json()["staff"]
    return next(s["uid"] for s in staff if s["email"] == email)


# ---------- Who gets in ----------


def test_only_admins_reach_the_admin_area(client):
    assert client.get("/v1/admin/staff", headers=ADMIN).status_code == 200
    for headers in (DOCTOR, NURSE):
        response = client.get("/v1/admin/staff", headers=headers)
        assert response.status_code == 403
        assert response.json()["detail"] == "Only admins can do this."


def test_admins_see_no_patient_data(client):
    new_patient(client)
    assert client.get("/v1/staff/patients", headers=ADMIN).status_code == 403


# ---------- Staff ----------


def test_invite_lists_the_new_account_with_its_role(client):
    response = client.post(
        "/v1/admin/staff",
        json={"email": "Nurse.New@mednova-hospital.org", "display_name": "Sam New", "role": "nurse"},
        headers=ADMIN,
    )
    assert response.status_code == 201
    assert response.json()["email"] == "nurse.new@mednova-hospital.org"

    listed = client.get("/v1/admin/staff", headers=ADMIN).json()["staff"]
    assert {"Sam New", "Admin Lee"} <= {s["display_name"] for s in listed}

    again = client.post(
        "/v1/admin/staff",
        json={"email": "nurse.new@mednova-hospital.org", "display_name": "Sam New", "role": "nurse"},
        headers=ADMIN,
    )
    assert again.status_code == 409


def test_only_hospital_emails_can_be_invited(client):
    response = client.post(
        "/v1/admin/staff", json={"email": "someone@gmail.com", "display_name": "X", "role": "doctor"}, headers=ADMIN
    )
    assert response.status_code == 422


def test_an_admin_change_wins_over_the_token_at_once(client):
    sign_in_everyone(client)
    nurse = uid_of(client, "nurse.kim@mednova-hospital.org")

    off = client.patch(f"/v1/admin/staff/{nurse}", json={"disabled": True}, headers=ADMIN)
    assert off.status_code == 200 and off.json()["disabled"] is True
    assert client.get("/v1/staff/patients", headers=NURSE).status_code == 403

    client.patch(f"/v1/admin/staff/{nurse}", json={"disabled": False, "role": None}, headers=ADMIN)
    assert client.get("/v1/staff/patients", headers=NURSE).status_code == 403  # no role now

    client.patch(f"/v1/admin/staff/{nurse}", json={"role": "doctor"}, headers=ADMIN)
    assert client.get("/v1/staff/patients", headers=NURSE).status_code == 200


def test_admins_cannot_change_their_own_access(client):
    sign_in_everyone(client)
    me = uid_of(client, "admin.lee@mednova-hospital.org")
    other = uid_of(client, "admin.ortiz@mednova-hospital.org")

    assert client.patch(f"/v1/admin/staff/{me}", json={"role": "nurse"}, headers=ADMIN).status_code == 409
    assert client.patch(f"/v1/admin/staff/{me}", json={"disabled": True}, headers=ADMIN).status_code == 409
    # Another admin can
    assert client.patch(f"/v1/admin/staff/{other}", json={"role": "doctor"}, headers=ADMIN).status_code == 200


def test_a_change_needs_something_to_change(client):
    sign_in_everyone(client)
    nurse = uid_of(client, "nurse.kim@mednova-hospital.org")
    assert client.patch(f"/v1/admin/staff/{nurse}", json={}, headers=ADMIN).status_code == 422
    assert client.patch("/v1/admin/staff/no-such-uid", json={"role": "nurse"}, headers=ADMIN).status_code == 404


# ---------- Audit log ----------


def test_staff_actions_are_logged_with_ids_only(client):
    patient_id = new_patient(client)
    client.get(f"/v1/staff/patients/{patient_id}", headers=DOCTOR)

    entries = client.get("/v1/admin/audit", params={"patient_id": patient_id}, headers=ADMIN).json()["entries"]
    actions = [e["action"] for e in entries]

    assert actions == ["patient.viewed", "patient.registered"]  # newest first
    assert all("Maria" not in (e["detail"] or "") for e in entries)
    assert entries[0]["actor_email"] == "dr.rivera@mednova-hospital.org"


def test_audit_filters_by_action_and_actor(client):
    new_patient(client)
    signed_in = client.get("/v1/admin/audit", params={"action": "signed_in", "actor": "rivera"}, headers=ADMIN).json()
    assert signed_in["total"] == 1
    assert client.get("/v1/admin/audit", params={"action": "made_up"}, headers=ADMIN).status_code == 422


# ---------- Phone models ----------


def add_model(db, version: int, status: str, percent: int = 0) -> ModelVersion:
    model = ModelVersion(
        model_id=f"parkinsons-risk-demo-v{version}", family="parkinsons-risk", version=version, pack_id="parkinsons",
        feature_spec_version=3, min_app_version="1.0.0", inputs=["move_mean"], output={"name": "off_risk"},
        test_cases=[], tflite_path=f"v{version}.tflite", sha256="0" * 64, size_bytes=1,
        status=status, rollout_percent=percent,
    )
    db.add(model)
    db.commit()
    return model


def test_models_show_the_live_version_and_its_health(client, db):
    add_model(db, 1, "active", 100)
    add_model(db, 2, "candidate")

    models = client.get("/v1/admin/models", headers=ADMIN).json()["models"]

    assert len(models) == 1
    family = models[0]
    assert family["id"] == "parkinsons-risk"
    assert family["live_version"] == "parkinsons-risk-demo-v1"
    assert family["available_versions"] == ["parkinsons-risk-demo-v2", "parkinsons-risk-demo-v1"]
    assert family["rollout"] is None
    assert (family["health"], family["drift"]) == ("healthy", "none")


def test_canary_then_live_then_rollback(client, db, pushes):
    add_model(db, 1, "active", 100)
    add_model(db, 2, "candidate")
    enrolled_patient(client)

    canary = client.post(
        "/v1/admin/models/parkinsons-risk/rollout",
        json={"version": "parkinsons-risk-demo-v2", "traffic_share": 0.1},
        headers=ADMIN,
    ).json()
    assert canary["rollout"]["version"] == "parkinsons-risk-demo-v2"
    assert canary["rollout"]["traffic_share"] == pytest.approx(0.1)
    assert ("push-token-1", "model_available") in pushes

    live = client.post(
        "/v1/admin/models/parkinsons-risk/rollout",
        json={"version": "parkinsons-risk-demo-v2", "traffic_share": 1},
        headers=ADMIN,
    ).json()
    assert live["live_version"] == "parkinsons-risk-demo-v2"
    assert live["previous_version"] == "parkinsons-risk-demo-v1"
    assert live["rollout"] is None

    back = client.post("/v1/admin/models/parkinsons-risk/rollback", headers=ADMIN).json()
    assert back["live_version"] == "parkinsons-risk-demo-v1"

    actions = [e["action"] for e in client.get("/v1/admin/audit", headers=ADMIN).json()["entries"]]
    assert actions.count("model.rollout") == 2 and actions.count("model.rollback") == 1


def test_rollback_stops_a_rollout_first(client, db):
    add_model(db, 1, "active", 100)
    add_model(db, 2, "canary", 20)

    stopped = client.post("/v1/admin/models/parkinsons-risk/rollback", headers=ADMIN).json()

    assert stopped["rollout"] is None and stopped["live_version"] == "parkinsons-risk-demo-v1"
    assert client.post("/v1/admin/models/parkinsons-risk/rollback", headers=ADMIN).status_code == 409


def test_rollout_refusals(client, db):
    add_model(db, 1, "active", 100)
    add_model(db, 2, "canary", 20)
    add_model(db, 3, "candidate")

    def rollout(version, share=0.5, family="parkinsons-risk"):
        return client.post(f"/v1/admin/models/{family}/rollout", json={"version": version, "traffic_share": share}, headers=ADMIN)

    assert rollout("parkinsons-risk-demo-v3").status_code == 409  # v2 is rolling out
    assert rollout("parkinsons-risk-demo-v1").status_code == 404  # already live
    assert rollout("parkinsons-risk-demo-v9").status_code == 404
    assert rollout("x", family="no-such-model").status_code == 404
    assert rollout("parkinsons-risk-demo-v2", share=0).status_code == 422


# ---------- Clinic settings ----------

SETTINGS = {
    "clinic_name": "Movement Disorders Clinic",
    "default_monitoring_days": 45,
    "default_alert_thresholds": {"off_hours_increase": 2, "dyskinesia_hours": 2, "missed_dose_share": 0.25, "low_wear_share": 0.5},
}


def test_settings_have_defaults_and_patients_on_defaults_follow_a_change(client):
    first = client.get("/v1/admin/settings", headers=ADMIN).json()
    assert first["default_monitoring_days"] == 30

    saved = client.put("/v1/admin/settings", json=SETTINGS, headers=ADMIN)
    assert saved.status_code == 200 and saved.json()["updated_by"] == "Admin Lee"

    patient_id = new_patient(client)
    plan = client.get(f"/v1/staff/patients/{patient_id}/care-plan", headers=DOCTOR).json()
    assert plan["uses_clinic_defaults"] is True
    assert plan["alert_thresholds"] == SETTINGS["default_alert_thresholds"]


def test_settings_are_checked(client):
    bad = {**SETTINGS, "default_monitoring_days": 0}
    assert client.put("/v1/admin/settings", json=bad, headers=ADMIN).status_code == 422
    assert client.put("/v1/admin/settings", json=SETTINGS, headers=DOCTOR).status_code == 403
