"""Visits and notes (app/routers/visits.py), the assistant stub, and ending monitoring and deleting
data (app/retention.py)."""
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.models import Enrollment, Message, Patient, Prescription, Visit
from app.retention import due_for_purge, purge_patient, window_ended
from tests.portal_helpers import ADMIN, DOCTOR, NURSE, PHONE, enrolled_patient, new_patient

OTHER_NURSE = {"Authorization": "Bearer dev-staff:nurse.ali@mednova-hospital.org"}


@pytest.fixture(autouse=True)
def _dev_auth(dev_auth):
    pass


def start(client, patient_id, headers=NURSE, when="2026-11-20T15:00:00Z"):
    return client.post(f"/v1/staff/patients/{patient_id}/visits", json={"visited_at": when, "setting": "clinic"}, headers=headers)


SIGNED = {
    "visited_at": "2026-11-20T15:00:00Z",
    "setting": "clinic",
    "medication_state": "on",
    "updrs_part3_total": 32,
    "rest_tremor_score": 2,
    "hoehn_yahr": 2.5,
    "plan": "Add an afternoon dose.",
    "next_visit_on": "2027-02-20",
    "note": "Doing well.",
}


# ---------- Visits ----------


def test_a_nurse_starts_and_a_doctor_signs(client):
    patient_id = new_patient(client)
    visit = start(client, patient_id)
    assert visit.status_code == 201
    visit_id = visit.json()["id"]
    assert visit.json()["status"] == "in_progress"
    assert visit.json()["started_by_name"] == "Nurse Kim"

    saved = client.patch(
        f"/v1/staff/patients/{patient_id}/visits/{visit_id}",
        json={"bp_lying": {"systolic": 130, "diastolic": 80}, "falls_since_last_visit": 1},
        headers=NURSE,
    )
    assert saved.status_code == 200 and saved.json()["bp_lying"] == {"systolic": 130, "diastolic": 80}

    signed = client.post(f"/v1/staff/patients/{patient_id}/visits/{visit_id}/sign", json=SIGNED, headers=DOCTOR)
    assert signed.status_code == 200
    assert signed.json()["status"] == "signed"
    assert signed.json()["signed_by_name"] == "Dr Rivera"
    assert signed.json()["updrs_part3_total"] == 32

    listed = client.get(f"/v1/staff/patients/{patient_id}/visits", headers=NURSE).json()["visits"]
    assert [v["id"] for v in listed] == [visit_id]


def test_clinical_ratings_and_signing_are_for_doctors(client):
    patient_id = new_patient(client)
    visit_id = start(client, patient_id).json()["id"]

    rating = client.patch(f"/v1/staff/patients/{patient_id}/visits/{visit_id}", json={"rest_tremor_score": 2}, headers=NURSE)
    sign = client.post(f"/v1/staff/patients/{patient_id}/visits/{visit_id}/sign", json=SIGNED, headers=NURSE)

    assert rating.status_code == 403 and rating.json()["detail"] == "Only doctors can record clinical ratings."
    assert sign.status_code == 403


def test_one_visit_in_progress_and_signed_visits_are_kept(client):
    patient_id = new_patient(client)
    visit_id = start(client, patient_id).json()["id"]
    assert start(client, patient_id).status_code == 409

    client.post(f"/v1/staff/patients/{patient_id}/visits/{visit_id}/sign", json=SIGNED, headers=DOCTOR)

    path = f"/v1/staff/patients/{patient_id}/visits/{visit_id}"
    assert client.patch(path, json={"plan": "changed"}, headers=DOCTOR).status_code == 409
    assert client.delete(path, headers=DOCTOR).status_code == 409
    assert client.post(f"{path}/sign", json=SIGNED, headers=DOCTOR).status_code == 409


def test_a_visit_in_progress_can_be_discarded(client):
    patient_id = new_patient(client)
    visit_id = start(client, patient_id).json()["id"]

    assert client.delete(f"/v1/staff/patients/{patient_id}/visits/{visit_id}", headers=NURSE).status_code == 204
    assert client.get(f"/v1/staff/patients/{patient_id}/visits", headers=NURSE).json()["visits"] == []


def test_visit_values_are_checked(client):
    patient_id = new_patient(client)
    visit_id = start(client, patient_id).json()["id"]
    path = f"/v1/staff/patients/{patient_id}/visits/{visit_id}"

    assert client.patch(path, json={"hoehn_yahr": 3.5}, headers=DOCTOR).status_code == 422
    assert client.patch(path, json={"moca_score": 31}, headers=DOCTOR).status_code == 422
    assert client.patch(path, json={"off_hours_per_day": 20, "dyskinesia_hours_per_day": 6}, headers=DOCTOR).status_code == 422
    assert client.post(f"{path}/sign", json={**SIGNED, "medication_state": None}, headers=DOCTOR).status_code == 422


def test_due_visits_come_from_the_last_signed_visits_next_date(client):
    patient_id = new_patient(client)
    visit_id = start(client, patient_id).json()["id"]
    client.post(f"/v1/staff/patients/{patient_id}/visits/{visit_id}/sign", json=SIGNED, headers=DOCTOR)

    due = client.get("/v1/staff/visits/due", params={"on": "2027-02-20"}, headers=NURSE).json()["due"]
    assert [(d["patient_id"], d["status"], d["last_visit_on"]) for d in due] == [(patient_id, "not_started", "2026-11-20")]

    start(client, patient_id, when="2027-02-20T15:00:00Z")
    due = client.get("/v1/staff/visits/due", params={"on": "2027-02-20"}, headers=NURSE).json()["due"]
    assert due[0]["status"] == "in_progress"

    assert client.get("/v1/staff/visits/due", params={"on": "2027-02-21"}, headers=NURSE).json()["due"] == []


# ---------- Notes ----------


def test_drafts_are_their_authors_until_signed(client):
    patient_id = new_patient(client)
    draft = client.post(
        f"/v1/staff/patients/{patient_id}/notes", json={"kind": "phone", "body": "Called about mornings.", "sign": False}, headers=NURSE
    ).json()
    path = f"/v1/staff/patients/{patient_id}/notes/{draft['id']}"

    assert client.get(f"/v1/staff/patients/{patient_id}/notes", headers=OTHER_NURSE).json()["notes"] == []
    assert client.patch(path, json={"body": "Mine now"}, headers=OTHER_NURSE).status_code == 403

    signed = client.patch(path, json={"body": "Called about stiff mornings.", "sign": True}, headers=NURSE)
    assert signed.status_code == 200 and signed.json()["signed_at"] is not None
    assert [n["id"] for n in client.get(f"/v1/staff/patients/{patient_id}/notes", headers=OTHER_NURSE).json()["notes"]] == [draft["id"]]

    assert client.patch(path, json={"body": "edit"}, headers=NURSE).status_code == 409
    assert client.delete(path, headers=NURSE).status_code == 409

    added = client.post(f"{path}/addenda", json={"body": "Called back: better."}, headers=OTHER_NURSE)
    assert added.status_code == 201
    assert added.json()["addenda"][0]["author_name"] == "Nurse Ali"


def test_a_draft_can_be_deleted_but_not_added_to(client):
    patient_id = new_patient(client)
    draft = client.post(
        f"/v1/staff/patients/{patient_id}/notes", json={"kind": "general", "body": "Draft", "sign": False}, headers=DOCTOR
    ).json()
    path = f"/v1/staff/patients/{patient_id}/notes/{draft['id']}"

    assert client.post(f"{path}/addenda", json={"body": "x"}, headers=DOCTOR).status_code == 409
    assert client.delete(path, headers=DOCTOR).status_code == 204
    assert client.delete(path, headers=DOCTOR).status_code == 404


# ---------- Assistant ----------


def test_assistant_answers_from_the_patients_data_and_logs_no_question(client):
    patient_id = new_patient(client)
    client.put(
        f"/v1/staff/patients/{patient_id}/prescription",
        json={"medicines": [{"name": "Levodopa", "dose": "100 mg", "times": ["08:00"]}]},
        headers=DOCTOR,
    )

    answer = client.post(
        f"/v1/staff/patients/{patient_id}/assistant/questions", json={"question": "What medicines is she on?"}, headers=DOCTOR
    ).json()

    assert "Levodopa 100 mg" in answer["answer"]
    assert answer["sources"][0]["kind"] == "medicines"
    entry = client.get("/v1/admin/audit", params={"action": "assistant.asked"}, headers=ADMIN).json()["entries"][0]
    assert entry["detail"] is None


# ---------- Ending monitoring and deleting data ----------


def test_the_window_running_out_ends_monitoring(client, db):
    patient_id = enrolled_patient(client)
    enrollment = db.query(Enrollment).filter_by(patient_id=uuid.UUID(patient_id)).one()
    enrollment.enrolled_at = datetime.now(UTC) - timedelta(days=31)
    db.commit()

    ended = window_ended(db)
    db.commit()

    assert [token for _, token in ended] == ["push-token-1"]
    assert client.get("/v1/me/care-plan", headers=PHONE).status_code == 403


def test_data_is_deleted_after_the_retention_days_and_the_record_kept(client, db, monkeypatch):
    from app.config import settings

    patient_id = enrolled_patient(client)
    client.put(
        f"/v1/staff/patients/{patient_id}/prescription",
        json={"medicines": [{"name": "Levodopa", "dose": "100 mg", "times": ["08:00"]}]},
        headers=DOCTOR,
    )
    client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "Hello"}, headers=DOCTOR)
    visit_id = start(client, patient_id).json()["id"]
    client.post(f"/v1/staff/patients/{patient_id}/visits/{visit_id}/sign", json=SIGNED, headers=DOCTOR)
    client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "Done"}, headers=DOCTOR)

    monkeypatch.setattr(settings, "data_retention_days", 30)
    assert due_for_purge(db) == []  # just ended

    monkeypatch.setattr(settings, "data_retention_days", 0)
    patients = due_for_purge(db)
    assert [str(p.id) for p in patients] == [patient_id]
    counts = purge_patient(db, patients[0])
    db.commit()

    assert counts["messages"] == 1
    pid = uuid.UUID(patient_id)
    db.expire_all()
    assert db.query(Message).filter_by(patient_id=pid).count() == 0
    assert db.query(Visit).filter_by(patient_id=pid).count() == 1
    assert db.query(Prescription).filter_by(patient_id=pid).count() == 1
    assert db.get(Patient, pid).enrollment.firebase_uid is None
    assert due_for_purge(db) == []  # once

