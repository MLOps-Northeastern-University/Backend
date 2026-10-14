from datetime import UTC, datetime, timedelta

from app.enrollment import create_patient_with_code


def make_patient(db, conditions=None):
    return create_patient_with_code(
        db,
        full_name="Test Patient",
        phone="+1 555 0100",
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
