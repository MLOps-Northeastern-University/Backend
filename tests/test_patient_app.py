from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select

from app.enrollment import create_patient_with_code
from app.models import DoseEvent, Prescription, QuestionnaireResponse, Recording


def make_patient(db, conditions=None):
    return create_patient_with_code(
        db,
        full_name="Test Patient",
        phone="+1 555 0100",
        age=67,
        sex="male",
        conditions=conditions or ["heart_failure"],
    )


def test_enroll_links_account(client, db, sign_in, patient_user):
    _, code = make_patient(db)
    sign_in(patient_user)

    response = client.post("/v1/enroll", json={"code": code})

    assert response.status_code == 200
    assert response.json()["patient_name"] == "Test Patient"
    assert response.json()["conditions"] == ["heart_failure"]


def test_code_accepts_lowercase_and_spaces(client, db, sign_in, patient_user):
    _, code = make_patient(db)
    sign_in(patient_user)

    response = client.post("/v1/enroll", json={"code": code.lower().replace("-", " ")})

    assert response.status_code == 200


def test_code_works_only_once(client, db, sign_in, patient_user, other_patient_user):
    _, code = make_patient(db)
    sign_in(patient_user)
    assert client.post("/v1/enroll", json={"code": code}).status_code == 200

    sign_in(other_patient_user)
    response = client.post("/v1/enroll", json={"code": code})

    assert response.status_code == 400


def test_wrong_code_rejected(client, db, sign_in, patient_user):
    make_patient(db)
    sign_in(patient_user)

    response = client.post("/v1/enroll", json={"code": "AAAA-BBBB"})

    assert response.status_code == 400


def test_expired_code_rejected(client, db, sign_in, patient_user):
    patient, code = make_patient(db)
    patient.enrollment.code_expires_at = datetime.now(UTC) - timedelta(minutes=1)
    db.commit()
    sign_in(patient_user)

    response = client.post("/v1/enroll", json={"code": code})

    assert response.status_code == 400


def test_account_links_to_only_one_patient(client, db, sign_in, patient_user):
    _, first_code = make_patient(db)
    _, second_code = make_patient(db)
    sign_in(patient_user)
    assert client.post("/v1/enroll", json={"code": first_code}).status_code == 200

    response = client.post("/v1/enroll", json={"code": second_code})

    assert response.status_code == 409


def test_staff_account_cannot_enroll(client, db, sign_in, nurse_user):
    _, code = make_patient(db)
    sign_in(nurse_user)

    response = client.post("/v1/enroll", json={"code": code})

    assert response.status_code == 403


def test_not_signed_in(client):
    response = client.post("/v1/me/push-token", json={"push_token": "test-phone-token-123"})
    assert response.status_code == 401


def test_unlinked_account_is_forbidden(client, sign_in, patient_user):
    sign_in(patient_user)

    response = client.get("/v1/me/care-plan")

    assert response.status_code == 403


def test_push_token_saved(client, db, sign_in, patient_user):
    patient, code = make_patient(db)
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})

    response = client.post("/v1/me/push-token", json={"push_token": "test-phone-token-123"})

    assert response.status_code == 204
    db.refresh(patient.enrollment)
    assert patient.enrollment.push_token == "test-phone-token-123"


def test_care_plan_has_one_pack_per_condition(client, db, sign_in, patient_user):
    _, code = make_patient(db, conditions=["heart_failure", "hypertension"])
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})

    response = client.get("/v1/me/care-plan")

    assert response.status_code == 200
    pack_ids = [pack["id"] for pack in response.json()["packs"]]
    assert pack_ids == ["heart_failure", "hypertension"]


WATCH_TASK = {
    "patient_id": "P017",
    "device": "watch",
    "wrist": "left",
    "side": "most_affected",
    "task": "finger_to_nose_left",
    "task_start": 1760900000,
    "task_end": 1760900015,
    "sampling_rate_hz": 50,
    "samples": [
        {"t": 1760900000.00, "x": 0.12, "y": -9.71, "z": 1.03},
        {"t": 1760900000.02, "x": 0.15, "y": -9.68, "z": 1.10},
    ],
}


def test_upload_recording_saves_it_for_this_patient(client, db, sign_in, patient_user):
    patient, code = make_patient(db, conditions=["parkinsons"])
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})

    response = client.post("/v1/me/recordings", json=WATCH_TASK)

    assert response.status_code == 201
    assert response.json()["sample_count"] == 2
    recording = db.get(Recording, UUID(response.json()["id"]))
    # Saved for the signed-in patient, not the "P017" the phone sent
    assert recording.patient_id == patient.id
    assert recording.task == "finger_to_nose_left"
    assert recording.samples[1] == {"t": 1760900000.02, "x": 0.15, "y": -9.68, "z": 1.10}


def test_recording_must_end_after_it_starts(client, db, sign_in, patient_user):
    _, code = make_patient(db)
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})

    response = client.post("/v1/me/recordings", json={**WATCH_TASK, "task_end": 1760899999})

    assert response.status_code == 422


def test_recording_needs_an_enrolled_patient(client, sign_in, patient_user):
    sign_in(patient_user)

    response = client.post("/v1/me/recordings", json=WATCH_TASK)

    assert response.status_code == 403


def test_recording_only_for_parkinsons_patients(client, db, sign_in, patient_user):
    _, code = make_patient(db, conditions=["heart_failure"])
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})

    response = client.post("/v1/me/recordings", json=WATCH_TASK)

    assert response.status_code == 403


DAILY_ANSWERS = {
    "condition": "parkinsons",
    "answered_at": 1760900000,
    "answers": {"tremor": 2, "fall": False, "meds_on_time": True},
}


def enrolled_parkinsons_patient(client, db, sign_in, patient_user):
    patient, code = make_patient(db, conditions=["parkinsons"])
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})
    return patient


def test_upload_responses_saves_answers(client, db, sign_in, patient_user):
    patient = enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    response = client.post("/v1/me/responses", json=DAILY_ANSWERS)

    assert response.status_code == 201
    assert response.json()["pack_version"] == 1
    saved = db.get(QuestionnaireResponse, UUID(response.json()["id"]))
    assert saved.patient_id == patient.id
    assert saved.answers == {"tremor": 2, "fall": False, "meds_on_time": True}


def test_responses_unknown_question_rejected(client, db, sign_in, patient_user):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    response = client.post(
        "/v1/me/responses", json={**DAILY_ANSWERS, "answers": {"blood_sugar": 1}}
    )

    assert response.status_code == 422


def test_responses_wrong_answer_type_rejected(client, db, sign_in, patient_user):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    out_of_range = client.post("/v1/me/responses", json={**DAILY_ANSWERS, "answers": {"tremor": 5}})
    number_for_yes_no = client.post("/v1/me/responses", json={**DAILY_ANSWERS, "answers": {"fall": 1}})

    assert out_of_range.status_code == 422
    assert number_for_yes_no.status_code == 422


def test_responses_for_other_condition_rejected(client, db, sign_in, patient_user):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    response = client.post("/v1/me/responses", json={**DAILY_ANSWERS, "condition": "hypertension"})

    assert response.status_code == 422


def add_medicine(db, patient, name="Levodopa/Carbidopa"):
    """Put one medicine on the patient's prescription, as the care team would."""
    medicine = Prescription(
        patient_id=patient.id,
        name=name,
        dose="100/25 mg",
        times=["08:00", "20:00"],
        prescribed_by="nurse-uid-1",
    )
    db.add(medicine)
    db.commit()
    return medicine


def test_care_plan_lists_current_medicines(client, db, sign_in, patient_user):
    patient = enrolled_parkinsons_patient(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)

    response = client.get("/v1/me/care-plan")

    assert response.json()["prescriptions"] == [
        {"id": str(medicine.id), "name": "Levodopa/Carbidopa", "dose": "100/25 mg", "times": ["08:00", "20:00"]}
    ]


def test_upload_doses_saves_time_taken(client, db, sign_in, patient_user):
    patient = enrolled_parkinsons_patient(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)

    response = client.post(
        "/v1/me/doses",
        json={"doses": [{"medicine_id": str(medicine.id), "taken_at": 1760900000}]},
    )

    assert response.status_code == 201
    assert response.json()["saved"] == 1
    dose = db.scalars(select(DoseEvent)).one()
    assert dose.medicine_id == medicine.id
    assert dose.patient_id == patient.id


def test_dose_for_someone_elses_medicine_rejected(client, db, sign_in, patient_user):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)
    other_patient, _ = make_patient(db, conditions=["parkinsons"])
    not_mine = add_medicine(db, other_patient)

    response = client.post(
        "/v1/me/doses",
        json={"doses": [{"medicine_id": str(not_mine.id), "taken_at": 1760900000}]},
    )

    assert response.status_code == 422
