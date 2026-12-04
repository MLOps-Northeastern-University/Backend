"""Archiving a patient (any clinician, restorable) and deleting one for good (doctors only, archived first)."""
import uuid

import pytest

from app.models import AuditEntry, ClinicianNote, Enrollment, Message, Patient, Prescription, Visit
from tests.portal_helpers import ADMIN, DOCTOR, NURSE, PHONE, enrolled_patient, new_patient
from tests.test_visits_and_retention import SIGNED, start


@pytest.fixture(autouse=True)
def _dev_auth(dev_auth):
    pass


def ended_patient(client, **changes) -> str:
    patient_id = enrolled_patient(client, **changes)
    ended = client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "Done"}, headers=DOCTOR)
    assert ended.status_code == 204
    return patient_id


def listed(client, **params) -> set[str]:
    return {p["id"] for p in client.get("/v1/staff/patients", params=params, headers=DOCTOR).json()["patients"]}


def test_an_archived_patient_leaves_the_list_and_comes_back_when_restored(client):
    kept = new_patient(client, full_name="Kept Patient")
    patient_id = ended_patient(client)

    archived = client.post(f"/v1/staff/patients/{patient_id}/archive", headers=NURSE)
    assert archived.status_code == 200 and archived.json()["archived_at"] is not None
    assert listed(client) == {kept}
    assert listed(client, archived="true") == {patient_id}
    searched = client.post("/v1/staff/patients/search", json={"archived": True}, headers=DOCTOR).json()
    assert [p["id"] for p in searched["patients"]] == [patient_id]
    # The page still opens, marked archived
    assert client.get(f"/v1/staff/patients/{patient_id}", headers=DOCTOR).json()["archived_at"] is not None

    restored = client.post(f"/v1/staff/patients/{patient_id}/restore", headers=DOCTOR)
    assert restored.status_code == 200 and restored.json()["archived_at"] is None
    assert listed(client) == {kept, patient_id}


def test_monitoring_must_end_before_archiving(client):
    patient_id = enrolled_patient(client)
    refused = client.post(f"/v1/staff/patients/{patient_id}/archive", headers=DOCTOR)
    assert refused.status_code == 409 and "End monitoring" in refused.json()["detail"]


def test_archiving_a_patient_who_never_enrolled_cancels_their_code(client, db):
    created = client.post("/v1/staff/patients", json={
        "full_name": "Never Came", "phone": "+1 555 0101", "age": 70, "sex": "male",
        "conditions": ["parkinsons"], "monitoring_days": 30}, headers=DOCTOR).json()
    assert client.post(f"/v1/staff/patients/{created['patient_id']}/archive", headers=DOCTOR).status_code == 200
    assert client.post("/v1/enroll", json={"code": created["one_time_code"]}, headers=PHONE).status_code != 200


def test_archive_and_restore_twice_are_refused(client):
    patient_id = ended_patient(client)
    assert client.post(f"/v1/staff/patients/{patient_id}/restore", headers=DOCTOR).status_code == 409
    assert client.post(f"/v1/staff/patients/{patient_id}/archive", headers=DOCTOR).status_code == 200
    assert client.post(f"/v1/staff/patients/{patient_id}/archive", headers=DOCTOR).status_code == 409


def test_archived_patients_leave_the_notifications_and_the_inbox_but_keep_their_own(client):
    patient_id = enrolled_patient(client)
    sent = client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "Hello"}, headers=DOCTOR)
    assert sent.status_code in (200, 201), sent.text
    client.post("/v1/me/messages", json={"body": "Hi back"}, headers=PHONE)
    client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "Done"}, headers=DOCTOR)
    inbox = {c["patient_id"] for c in client.get("/v1/staff/inbox", headers=DOCTOR).json()["conversations"]}
    assert patient_id in inbox

    client.post(f"/v1/staff/patients/{patient_id}/archive", headers=DOCTOR)
    inbox = {c["patient_id"] for c in client.get("/v1/staff/inbox", headers=DOCTOR).json()["conversations"]}
    assert patient_id not in inbox
    assert client.get("/v1/staff/check-ins", headers=DOCTOR).status_code == 200
    own = client.get("/v1/staff/check-ins", params={"patient_id": patient_id}, headers=DOCTOR)
    assert own.status_code == 200


def test_the_nightly_job_archives_a_day_after_monitoring_ends_and_not_again_once_restored(client, db, monkeypatch):
    from datetime import timedelta

    from app.config import settings
    from app.retention import archive_ended

    patient_id = ended_patient(client)
    active = enrolled_patient(client, headers={"Authorization": "Bearer dev-phone-2"}, full_name="Still Going")
    monkeypatch.setattr(settings, "archive_after_days", 1)
    assert archive_ended(db) == []                                     # ended just now

    pid = uuid.UUID(patient_id)
    enrollment = db.get(Patient, pid).enrollment
    enrollment.ended_at = enrollment.ended_at - timedelta(days=2)
    db.commit()
    archived = archive_ended(db)
    db.commit()
    assert [str(p.id) for p in archived] == [patient_id]
    assert db.get(Patient, pid).archived_by == "auto"
    assert listed(client) == {active}

    client.post(f"/v1/staff/patients/{patient_id}/restore", headers=DOCTOR)
    db.expire_all()
    assert archive_ended(db) == []                                     # restored after it ended: stays
    assert patient_id in listed(client)


def test_only_a_doctor_can_delete_and_only_an_archived_patient(client):
    patient_id = ended_patient(client)
    body = {"confirm_name": "Maria Alvarez"}
    not_archived = client.post(f"/v1/staff/patients/{patient_id}/delete", json=body, headers=DOCTOR)
    assert not_archived.status_code == 409
    client.post(f"/v1/staff/patients/{patient_id}/archive", headers=DOCTOR)
    for someone in (NURSE, ADMIN):
        assert client.post(f"/v1/staff/patients/{patient_id}/delete", json=body, headers=someone).status_code == 403
    wrong = client.post(f"/v1/staff/patients/{patient_id}/delete", json={"confirm_name": "Maria"}, headers=DOCTOR)
    assert wrong.status_code == 422


def test_deleting_removes_every_record_and_keeps_one_audit_entry(client, db):
    patient_id = enrolled_patient(client)
    other = new_patient(client, full_name="Someone Else")
    client.put(f"/v1/staff/patients/{patient_id}/prescription",
               json={"medicines": [{"name": "Levodopa", "dose": "100 mg", "times": ["08:00"]}]}, headers=DOCTOR)
    client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "Hello"}, headers=DOCTOR)
    visit_id = start(client, patient_id).json()["id"]
    client.post(f"/v1/staff/patients/{patient_id}/visits/{visit_id}/sign", json=SIGNED, headers=DOCTOR)
    client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "Done"}, headers=DOCTOR)
    client.post(f"/v1/staff/patients/{patient_id}/archive", headers=DOCTOR)

    deleted = client.post(f"/v1/staff/patients/{patient_id}/delete", json={"confirm_name": " maria alvarez "},
                          headers=DOCTOR)
    assert deleted.status_code == 204, deleted.text

    pid = uuid.UUID(patient_id)
    db.expire_all()
    assert db.get(Patient, pid) is None
    for table in (Enrollment, Message, Prescription, Visit, ClinicianNote):
        assert db.query(table).filter_by(patient_id=pid).count() == 0, table.__tablename__
    assert client.get(f"/v1/staff/patients/{patient_id}", headers=DOCTOR).status_code == 404
    assert db.get(Patient, uuid.UUID(other)) is not None                 # nobody else's
    entries = db.query(AuditEntry).filter_by(patient_id=pid, action="patient.deleted").all()
    assert len(entries) == 1 and "Maria" not in (entries[0].detail or "")
