import re
import uuid

NEW_PATIENT = {
    "full_name": "Ayush Kumar",
    "phone": "+1 555 0100",
    "age": 67,
    "sex": "male",
    "conditions": ["heart_failure"],
    "monitoring_days": 30,
}


def test_nurse_creates_patient_and_gets_code(client, sign_in, nurse_user):
    sign_in(nurse_user)

    response = client.post("/v1/staff/patients", json=NEW_PATIENT)

    assert response.status_code == 201
    assert re.fullmatch(r"[A-Z2-9]{4}-[A-Z2-9]{4}", response.json()["one_time_code"])


def test_unknown_condition_rejected(client, sign_in, nurse_user):
    sign_in(nurse_user)

    response = client.post("/v1/staff/patients", json={**NEW_PATIENT, "conditions": ["flu"]})

    assert response.status_code == 422


def test_patient_list_search_and_filter(client, sign_in, nurse_user):
    sign_in(nurse_user)
    client.post("/v1/staff/patients", json=NEW_PATIENT)
    client.post("/v1/staff/patients", json={**NEW_PATIENT, "full_name": "Priya Nair"})

    everyone = client.get("/v1/staff/patients").json()
    found = client.get("/v1/staff/patients", params={"search": "priya"}).json()
    active = client.get("/v1/staff/patients", params={"status": "active"}).json()

    assert everyone["total"] == 2
    assert [patient["full_name"] for patient in found["patients"]] == ["Priya Nair"]
    assert active["total"] == 0


def test_patient_detail(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]

    response = client.get(f"/v1/staff/patients/{patient_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "pending"
    assert response.json()["created_by"] == nurse_user["uid"]
    assert response.json()["age"] == 67
    assert response.json()["sex"] == "male"


def test_unknown_sex_rejected(client, sign_in, nurse_user):
    sign_in(nurse_user)

    response = client.post("/v1/staff/patients", json={**NEW_PATIENT, "sex": "x"})

    assert response.status_code == 422


def test_unknown_patient_is_404(client, sign_in, nurse_user):
    sign_in(nurse_user)

    response = client.get(f"/v1/staff/patients/{uuid.uuid4()}")

    assert response.status_code == 404


def test_gmail_account_cannot_use_portal(client, sign_in, nurse_user):
    gmail_nurse = {
        **nurse_user,
        "email": "nurse@gmail.com",
        "firebase": {"sign_in_provider": "google.com"},
    }
    sign_in(gmail_nurse)

    response = client.get("/v1/staff/patients")

    assert response.status_code == 403


def test_hospital_account_without_role_forbidden(client, sign_in, nurse_user):
    no_role = {key: value for key, value in nurse_user.items() if key != "role"}
    sign_in(no_role)

    response = client.get("/v1/staff/patients")

    assert response.status_code == 403


def test_patient_cannot_use_portal(client, sign_in, patient_user):
    sign_in(patient_user)

    response = client.get("/v1/staff/patients")

    assert response.status_code == 403


PRESCRIPTION = {
    "medicines": [
        {"name": "Levodopa/Carbidopa", "dose": "100/25 mg", "times": ["20:00", "08:00", "14:00"]},
        {"name": "Pramipexole", "dose": "0.25 mg", "times": ["08:00"]},
    ]
}


def test_set_prescription_returns_medicines_with_ids(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]

    response = client.put(f"/v1/staff/patients/{patient_id}/prescription", json=PRESCRIPTION)

    assert response.status_code == 200
    medicines = response.json()
    assert [medicine["name"] for medicine in medicines] == ["Levodopa/Carbidopa", "Pramipexole"]
    assert medicines[0]["times"] == ["08:00", "14:00", "20:00"]
    assert all("id" in medicine for medicine in medicines)


def test_new_prescription_replaces_the_old_one(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]
    client.put(f"/v1/staff/patients/{patient_id}/prescription", json=PRESCRIPTION)

    only_levodopa = {"medicines": [PRESCRIPTION["medicines"][0]]}
    client.put(f"/v1/staff/patients/{patient_id}/prescription", json=only_levodopa)

    detail = client.get(f"/v1/staff/patients/{patient_id}").json()
    assert [medicine["name"] for medicine in detail["prescription"]] == ["Levodopa/Carbidopa"]


def test_prescription_bad_time_rejected(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]
    bad = {"medicines": [{"name": "Levodopa", "dose": "100 mg", "times": ["25:00"]}]}

    response = client.put(f"/v1/staff/patients/{patient_id}/prescription", json=bad)

    assert response.status_code == 422


def test_prescription_for_unknown_patient_is_404(client, sign_in, nurse_user):
    sign_in(nurse_user)

    response = client.put(f"/v1/staff/patients/{uuid.uuid4()}/prescription", json=PRESCRIPTION)

    assert response.status_code == 404


# ---- Parkinson's: the side it affects more, and DBS ------------------------------------------

PARKINSONS_PATIENT = {**NEW_PATIENT, "conditions": ["parkinsons"]}


def test_a_parkinsons_patient_can_be_created_with_side_and_dbs(client, sign_in, nurse_user):
    sign_in(nurse_user)
    body = {**PARKINSONS_PATIENT, "affected_side": "right", "dbs": False}
    patient_id = client.post("/v1/staff/patients", json=body).json()["patient_id"]

    detail = client.get(f"/v1/staff/patients/{patient_id}").json()

    assert (detail["affected_side"], detail["dbs"]) == ("right", False)


def test_side_and_dbs_are_optional_and_can_be_set_later(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=PARKINSONS_PATIENT).json()["patient_id"]
    assert client.get(f"/v1/staff/patients/{patient_id}").json()["affected_side"] is None

    response = client.patch(f"/v1/staff/patients/{patient_id}", json={"affected_side": "left"})
    assert response.status_code == 200
    assert (response.json()["affected_side"], response.json()["dbs"]) == ("left", None)

    response = client.patch(f"/v1/staff/patients/{patient_id}", json={"dbs": True})
    assert (response.json()["affected_side"], response.json()["dbs"]) == ("left", True)   # left unchanged


def test_a_side_must_be_left_or_right(client, sign_in, nurse_user):
    sign_in(nurse_user)
    response = client.post("/v1/staff/patients", json={**PARKINSONS_PATIENT, "affected_side": "both"})
    assert response.status_code == 422


def test_updating_an_unknown_patient_is_404(client, sign_in, nurse_user):
    sign_in(nurse_user)
    response = client.patch(f"/v1/staff/patients/{uuid.uuid4()}", json={"dbs": True})
    assert response.status_code == 404


def test_a_patient_cannot_update_patients(client, sign_in, patient_user):
    sign_in(patient_user)
    response = client.patch(f"/v1/staff/patients/{uuid.uuid4()}", json={"dbs": True})
    assert response.status_code == 403


# ---- Corrections and monitoring length (PATCH) -------------------------------------------------

def _enrolled(db, patient_id: str, days_ago: float, status: str = "active"):
    """Mark the patient as enrolled `days_ago` days ago, as their app would."""
    from datetime import UTC, datetime, timedelta

    from app.models import Patient

    enrollment = db.get(Patient, uuid.UUID(patient_id)).enrollment
    enrollment.status = status
    enrollment.enrolled_at = datetime.now(UTC) - timedelta(days=days_ago)
    db.commit()


def test_name_phone_and_monitoring_days_can_be_corrected(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]

    response = client.patch(
        f"/v1/staff/patients/{patient_id}",
        json={"full_name": "Ayush K. Kumar", "phone": "+1 555 0199", "monitoring_days": 45},
    )

    assert response.status_code == 200
    detail = response.json()
    assert (detail["full_name"], detail["phone"], detail["monitoring_days"]) == (
        "Ayush K. Kumar", "+1 555 0199", 45)
    assert detail["age"] == NEW_PATIENT["age"]   # left out, so unchanged


def test_a_field_the_backend_doesnt_know_is_rejected_not_ignored(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]

    response = client.patch(f"/v1/staff/patients/{patient_id}", json={"age": 70})

    assert response.status_code == 422


def test_name_and_phone_cant_be_emptied_or_malformed(client, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]

    for body in ({"full_name": None}, {"full_name": ""}, {"phone": None}, {"phone": "call me"},
                 {"monitoring_days": None}, {"monitoring_days": 91}):
        assert client.patch(f"/v1/staff/patients/{patient_id}", json=body).status_code == 422, body


def test_monitoring_cant_be_shortened_to_before_today(client, db, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]
    _enrolled(db, patient_id, days_ago=9.5)   # day 10

    too_short = client.patch(f"/v1/staff/patients/{patient_id}", json={"monitoring_days": 9})
    today = client.patch(f"/v1/staff/patients/{patient_id}", json={"monitoring_days": 10})

    assert too_short.status_code == 422
    assert "10 days" in too_short.json()["detail"]
    assert today.status_code == 200 and today.json()["monitoring_days"] == 10


def test_monitoring_length_is_fixed_once_ended(client, db, sign_in, nurse_user):
    sign_in(nurse_user)
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT).json()["patient_id"]
    _enrolled(db, patient_id, days_ago=5, status="ended")

    response = client.patch(f"/v1/staff/patients/{patient_id}", json={"monitoring_days": 60})
    name = client.patch(f"/v1/staff/patients/{patient_id}", json={"full_name": "Still Correctable"})

    assert response.status_code == 409
    assert name.status_code == 200
