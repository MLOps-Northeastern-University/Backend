"""The care portal's patient endpoints added for Careportal's proposals (openapi/PROPOSED.md items
1, 2, 3 and 6), and the staff versions of what was /dev only (app/routers/staff_care.py)."""
import base64
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.models import Alert, Enrollment, Patient
from tests.portal_helpers import DOCTOR, NURSE, PHONE, enrolled_patient, new_patient, phone


@pytest.fixture(autouse=True)
def _dev_auth(dev_auth):
    pass


# ---------- The list: age, sex, flag, urgency ----------


def test_list_rows_carry_age_sex_and_flag(client):
    pending = new_patient(client, full_name="Zed Pending")
    active = enrolled_patient(client, full_name="Ann Active")

    rows = {p["id"]: p for p in client.get("/v1/staff/patients", headers=DOCTOR).json()["patients"]}

    assert (rows[active]["age"], rows[active]["sex"]) == (68, "female")
    assert rows[active]["flag"] == {"kind": "stable", "value": None}
    assert rows[pending]["flag"] is None  # not being monitored


def test_a_fall_puts_the_patient_first_and_in_needs_review(client, db):
    enrolled_patient(client, full_name="Ann Stable")
    falling = enrolled_patient(client, push_token=None, headers=phone("phone-2"), full_name="Zoe Fall")
    db.add(Alert(patient_id=uuid.UUID(falling), kind="safety_rule", rule_id="FALL_REPORTED", reason="Check-in"))
    db.commit()

    everyone = client.get("/v1/staff/patients", headers=DOCTOR).json()["patients"]
    assert everyone[0]["id"] == falling
    assert everyone[0]["flag"]["kind"] == "fall_reported"

    review = client.get("/v1/staff/patients", params={"flag_group": "needs_review"}, headers=DOCTOR).json()
    assert [p["id"] for p in review["patients"]] == [falling]
    assert review["total"] == 1


def test_not_synced_for_days_is_a_data_issue(client, db):
    patient_id = enrolled_patient(client)
    enrollment = db.query(Enrollment).filter_by(patient_id=uuid.UUID(patient_id)).one()
    enrollment.enrolled_at = datetime.now(UTC) - timedelta(days=4)
    db.commit()

    row = client.get("/v1/staff/patients", headers=DOCTOR).json()["patients"][0]

    assert row["flag"]["kind"] == "not_synced"
    assert row["flag"]["value"] >= 3


def test_search_in_the_body_keeps_names_out_of_the_url(client):
    new_patient(client, full_name="Priya Nair")
    new_patient(client, full_name="Ayush Kumar")

    found = client.post("/v1/staff/patients/search", json={"search": "priya"}, headers=DOCTOR).json()

    assert [p["full_name"] for p in found["patients"]] == ["Priya Nair"]


# ---------- Correcting a patient ----------


def test_one_patch_corrects_details_and_sets_side_and_dbs(client):
    patient_id = new_patient(client)

    response = client.patch(
        f"/v1/staff/patients/{patient_id}",
        json={"full_name": "Maria L. Alvarez", "phone": "+1 555 0199", "affected_side": "right", "dbs": False},
        headers=NURSE,
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["full_name"], body["phone"], body["affected_side"], body["dbs"]) == (
        "Maria L. Alvarez", "+1 555 0199", "right", False,
    )


def test_a_name_can_be_corrected_but_not_cleared(client):
    patient_id = new_patient(client)
    assert client.patch(f"/v1/staff/patients/{patient_id}", json={"full_name": None}, headers=DOCTOR).status_code == 422


def test_monitoring_cannot_be_shorter_than_the_days_already_monitored(client, db):
    patient_id = enrolled_patient(client)
    enrollment = db.query(Enrollment).filter_by(patient_id=uuid.UUID(patient_id)).one()
    enrollment.enrolled_at = datetime.now(UTC) - timedelta(days=9)
    db.commit()

    too_short = client.patch(f"/v1/staff/patients/{patient_id}", json={"monitoring_days": 5}, headers=DOCTOR)
    longer = client.patch(f"/v1/staff/patients/{patient_id}", json={"monitoring_days": 60}, headers=DOCTOR)

    assert too_short.status_code == 422
    assert longer.status_code == 200 and longer.json()["monitoring_days"] == 60


def test_monitoring_days_cannot_change_once_ended(client):
    patient_id = enrolled_patient(client)
    client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "Readmitted"}, headers=DOCTOR)

    response = client.patch(f"/v1/staff/patients/{patient_id}", json={"monitoring_days": 40}, headers=DOCTOR)

    assert response.status_code == 409


# ---------- Care plan ----------

THRESHOLDS = {"off_hours_increase": 1.5, "dyskinesia_hours": 3, "missed_dose_share": 0.3, "low_wear_share": 0.5}


def test_care_plan_starts_with_the_clinic_defaults_then_the_patients_own(client):
    patient_id = enrolled_patient(client)

    plan = client.get(f"/v1/staff/patients/{patient_id}/care-plan", headers=NURSE).json()
    assert plan["uses_clinic_defaults"] is True
    assert plan["updated_by"] is None

    saved = client.put(
        f"/v1/staff/patients/{patient_id}/care-plan",
        json={"watch_wrist": "left", "alert_thresholds": THRESHOLDS},
        headers=NURSE,
    ).json()
    assert saved["uses_clinic_defaults"] is False
    assert saved["watch_wrist"] == "left"
    assert saved["alert_thresholds"] == THRESHOLDS
    assert saved["updated_by"] == "Nurse Kim"

    # The phone gets the wrist in its watch settings
    watch = client.get("/v1/me/care-plan", headers=PHONE).json()["settings"]["watch"]
    assert watch["wrist"] == "left"


def test_thresholds_out_of_range_are_rejected(client):
    patient_id = new_patient(client)
    response = client.put(
        f"/v1/staff/patients/{patient_id}/care-plan",
        json={"watch_wrist": "left", "alert_thresholds": {**THRESHOLDS, "low_wear_share": 2}},
        headers=NURSE,
    )
    assert response.status_code == 422


# ---------- Ending monitoring, and pushes ----------


def test_ending_monitoring_tells_the_phone_and_blocks_it(client, pushes):
    patient_id = enrolled_patient(client)

    response = client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "Readmitted"}, headers=DOCTOR)

    assert response.status_code == 204
    assert ("push-token-1", "enrollment_ended") in pushes
    assert client.get("/v1/me/care-plan", headers=PHONE).status_code == 403
    assert client.get(f"/v1/staff/patients/{patient_id}", headers=DOCTOR).json()["status"] == "ended"
    # Only once
    again = client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "x"}, headers=DOCTOR)
    assert again.status_code == 409


def test_staff_changes_push_the_matching_type(client, pushes):
    patient_id = enrolled_patient(client)

    client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "How are you?"}, headers=DOCTOR)
    client.post(f"/v1/staff/patients/{patient_id}/check-in-requests", headers=DOCTOR)
    client.put(
        f"/v1/staff/patients/{patient_id}/prescription",
        json={"medicines": [{"name": "Levodopa", "dose": "100 mg", "times": ["08:00"]}]},
        headers=DOCTOR,
    )

    assert [push_type for _, push_type in pushes] == ["new_message", "checkin_requested", "care_plan_changed"]
    # Type only, never health data
    assert all(token == "push-token-1" for token, _ in pushes)


def test_no_push_without_a_token_or_with_pushes_off(client, pushes, monkeypatch):
    patient_id = enrolled_patient(client, push_token=None)
    client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "Hi"}, headers=DOCTOR)
    assert pushes == []

    from app.config import settings

    monkeypatch.setattr(settings, "push_enabled", False)
    client.post("/v1/me/push-token", json={"push_token": "push-token-2"}, headers=PHONE)
    client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "Hi again"}, headers=DOCTOR)
    assert pushes == []


# ---------- Care team, appointments, labs, requests ----------


def test_care_team_and_appointments_reach_the_phone(client, pushes):
    patient_id = enrolled_patient(client)

    team = {"contacts": [{"doctor": "Dr Rivera", "hospital": "MedNova", "clinic_phone": "+1 555 0101", "hours": "9-5"}]}
    assert client.put(f"/v1/staff/patients/{patient_id}/care-team", json=team, headers=NURSE).status_code == 200

    start = (datetime.now(UTC) + timedelta(days=3)).replace(microsecond=0)
    booked = client.post(
        f"/v1/staff/patients/{patient_id}/appointments",
        json={"start": start.isoformat(), "minutes": 30, "with_whom": "Dr Rivera", "location": "Room 4"},
        headers=NURSE,
    )
    assert booked.status_code == 201

    plan = client.get("/v1/me/care-plan", headers=PHONE).json()
    assert plan["care_team"][0]["doctor"] == "Dr Rivera"
    assert plan["appointments"][0]["id"] == booked.json()["appointment_id"]

    cancelled = client.post(f"/v1/staff/patients/{patient_id}/appointments/{booked.json()['appointment_id']}/cancel", headers=NURSE)
    assert cancelled.json()["status"] == "cancelled"
    assert [t for _, t in pushes] == ["care_plan_changed"] * 3


def test_a_lab_with_its_pdf_reaches_the_phone(client, pushes):
    patient_id = enrolled_patient(client)
    pdf = base64.b64encode(b"%PDF-1.4 test report").decode()

    added = client.post(
        f"/v1/staff/patients/{patient_id}/labs",
        json={"test_name": "HbA1c", "value": 5.6, "unit": "%", "collected_on": "2026-11-20", "pdf_base64": pdf},
        headers=DOCTOR,
    )

    assert added.status_code == 201 and added.json()["has_file"] is True
    assert pushes[-1][1] == "lab_added"
    labs = client.get("/v1/me/labs", headers=PHONE).json()["labs"]
    assert labs[0]["test_name"] == "HbA1c"


def test_a_lab_file_must_be_a_pdf(client):
    patient_id = new_patient(client)
    not_pdf = base64.b64encode(b"hello").decode()
    response = client.post(
        f"/v1/staff/patients/{patient_id}/labs",
        json={"test_name": "HbA1c", "collected_on": "2026-11-20", "pdf_base64": not_pdf},
        headers=DOCTOR,
    )
    assert response.status_code == 422


def test_answering_a_request_books_it_and_tells_the_patient(client, pushes):
    patient_id = enrolled_patient(client)
    client.post("/v1/me/requests", json={"client_id": "r1", "type": "appointment", "reason": "Stiff mornings"}, headers=PHONE)

    requests = client.get(f"/v1/staff/patients/{patient_id}/requests", headers=NURSE).json()["requests"]
    assert requests[0]["status"] == "open" and requests[0]["reason"] == "Stiff mornings"

    start = (datetime.now(UTC) + timedelta(days=2)).replace(microsecond=0)
    answered = client.post(
        f"/v1/staff/patients/{patient_id}/requests/{requests[0]['request_id']}/answer",
        json={"status": "scheduled", "note": "See you Tuesday", "appointment": {"start": start.isoformat(), "location": "Room 4"}},
        headers=NURSE,
    )

    assert answered.status_code == 200
    assert answered.json()["appointment"]["appointment_id"] is not None
    on_phone = client.get("/v1/me/requests", headers=PHONE).json()["requests"][0]
    assert on_phone["status"] == "scheduled"
    assert pushes[-1][1] == "new_message"


def test_unknown_request_or_patient_is_404(client):
    patient_id = new_patient(client)
    assert client.post(
        f"/v1/staff/patients/{patient_id}/requests/req_999/answer", json={"status": "closed"}, headers=NURSE
    ).status_code == 404
    assert client.get(f"/v1/staff/patients/{uuid.uuid4()}/care-plan", headers=NURSE).status_code == 404


# ---------- Dose response ----------


def test_dose_response_averages_the_scores_around_each_dose(client):
    patient_id = enrolled_patient(client)
    client.put(
        f"/v1/staff/patients/{patient_id}/prescription",
        json={"medicines": [{"name": "Levodopa/Carbidopa", "dose": "100/25 mg", "times": ["08:00"]}]},
        headers=DOCTOR,
    )
    medicine_id = client.get("/v1/me/care-plan", headers=PHONE).json()["prescriptions"][0]["id"]
    dose_hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=3)
    predictions = [
        {"client_id": f"p{i}", "model_id": "m", "pack_id": "parkinsons", "made_at": datetime.now(UTC).isoformat(),
         "hour_start": (dose_hour + timedelta(hours=i)).isoformat(), "output": [risk]}
        for i, risk in [(-1, 0.9), (0, 0.8), (1, 0.2), (2, 0.1)]
    ]
    client.post("/v1/me/predictions", json={"predictions": predictions}, headers=PHONE)
    client.post("/v1/me/doses", json={"doses": [
        {"medicine_id": medicine_id, "client_id": "d1", "taken_at": (dose_hour + timedelta(minutes=10)).isoformat()},
    ]}, headers=PHONE)

    response = client.get(f"/v1/staff/patients/{patient_id}/monitoring/dose-response", headers=DOCTOR).json()

    assert response["medicine_name"] == "Levodopa/Carbidopa"
    assert response["doses_counted"] == 1
    points = {p["minutes"]: p["tremor"] for p in response["points"]}
    assert points[-60] == pytest.approx(3.6)
    assert points[60] == pytest.approx(0.8)


def test_dose_response_without_medicines_is_empty(client):
    patient_id = enrolled_patient(client)
    response = client.get(f"/v1/staff/patients/{patient_id}/monitoring/dose-response", headers=DOCTOR).json()
    assert response["medicine_name"] is None and response["points"] == []


def test_patient_record_is_untouched_by_a_view(client, db):
    patient_id = new_patient(client)
    client.get(f"/v1/staff/patients/{patient_id}", headers=DOCTOR)
    assert db.get(Patient, uuid.UUID(patient_id)).full_name == "Maria Alvarez"
