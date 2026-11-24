import base64
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from uuid import UUID

import numpy as np
import pytest
from sqlalchemy import func, select

from app import auth, phone_models
from app.config import settings
from app.enrollment import create_patient_with_code
from app.firebase import NOT_SIGNED_IN
from app.packs import fired_rules
from app.models import (
    Alert,
    Appointment,
    DoseEvent,
    LabResult,
    Message,
    ModelStatus,
    ModelVersion,
    PatientRequest,
    Prediction,
    Prescription,
    ProfileChange,
    QuestionnaireResponse,
    Reading,
    Recording,
    WatchChunk,
    WristHour,
    as_utc,
)
from app.watch import encode_chunk
from app.wrist_features import FEATURE_NAMES, hour_features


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


# One check-in as the app sends it (core/pack/CheckInResponse.java), with the hour it asks about
CHECK_IN = {
    "client_id": "checkin-1",
    "condition": "parkinsons",
    "pack_version": 2,
    "answered_at": "2026-11-14T15:20:00Z",
    "period_start": "2026-11-14T14:00:00Z",
    "trigger": "daily",
    "answers": {"kinesia": "Slight akinesia (a little stiff or slow)", "tremor": "Slight", "fall": "No"},
}


def send_check_in(client, body=CHECK_IN):
    return client.post("/v1/me/responses", json=body)


def enrolled_parkinsons_patient(client, db, sign_in, patient_user):
    patient, code = make_patient(db, conditions=["parkinsons"])
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})
    return patient


def test_upload_responses_saves_answers_and_their_hour(client, db, sign_in, patient_user):
    patient = enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    response = send_check_in(client)

    assert response.status_code == 201
    saved = db.scalars(select(QuestionnaireResponse)).one()
    assert response.json() == {"id": str(saved.id), "condition": "parkinsons", "pack_version": 2}
    assert saved.patient_id == patient.id
    assert (saved.condition, saved.pack_version, saved.trigger) == ("parkinsons", 2, "daily")
    assert saved.answers == CHECK_IN["answers"]
    assert as_utc(saved.period_start) == datetime(2026, 11, 14, 14, tzinfo=UTC)
    assert as_utc(saved.period_end) == datetime(2026, 11, 14, 15, tzinfo=UTC)


def test_response_without_an_hour_is_kept(client, db, sign_in, patient_user):
    """An app that doesn't send the hour yet: kept, but not matched with predictions."""
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)
    body = {key: value for key, value in CHECK_IN.items() if key != "period_start"}

    assert send_check_in(client, body).status_code == 201
    saved = db.scalars(select(QuestionnaireResponse)).one()
    assert (saved.period_start, saved.period_end) == (None, None)


@pytest.mark.parametrize("change", [
    {"condition": "hypertension"},  # not one of the patient's conditions
    {"answered_at": None},
    {"answers": {}},
    {"answers": {"blood_sugar": "No"}},  # not a question in the pack
    {"answers": {"tremor": "Very bad"}},  # not one of the options
    {"answers": {"fall": True}},  # the app sends the option text
    {"period_start": "yesterday"},
    {"period_start": "2026-11-14T16:00:00Z"},  # after it was answered
    {"period_start": "2026-11-14T14:20:00Z"},  # not on the hour
    {"period_start": "2026-11-14T14:00:03Z"},
])
def test_bad_response_rejected(client, db, sign_in, patient_user, change):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    response = send_check_in(client, {**CHECK_IN, **change})

    assert response.status_code == 422
    assert db.scalars(select(QuestionnaireResponse)).all() == []


def test_hour_in_another_time_zone_is_read_as_utc(client, db, sign_in, patient_user):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    send_check_in(client, {**CHECK_IN, "period_start": "2026-11-14T09:00:00-05:00"})

    saved = db.scalars(select(QuestionnaireResponse)).one()
    assert as_utc(saved.period_start) == datetime(2026, 11, 14, 14, tzinfo=UTC)


@pytest.mark.parametrize("answers, status_code", [
    ({"breathless": 2, "meds_taken": "Yes"}, 201),
    ({"breathless": 5}, 422),  # over the max
    ({"breathless": True}, 422),
    ({"breathless": float("nan")}, 422),
])
def test_number_answers_checked(client, db, sign_in, patient_user, answers, status_code):
    patient, code = make_patient(db, conditions=["heart_failure"])
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})
    body = {**CHECK_IN, "condition": "heart_failure", "period_start": None, "answers": answers}

    # httpx won't write NaN, but Python's json does, as a phone could
    response = client.post("/v1/me/responses", content=json.dumps(body), headers={"content-type": "application/json"})

    assert response.status_code == status_code


FALL = {**CHECK_IN, "answers": {"tremor": "Slight", "fall": "Yes"}}


def test_fall_in_a_check_in_opens_an_alert(client, db, sign_in, patient_user):
    patient = enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    response = send_check_in(client, FALL)

    assert response.status_code == 201
    alert = db.scalars(select(Alert)).one()
    assert alert.patient_id == patient.id
    assert (alert.kind, alert.rule_id, alert.status) == ("safety_rule", "FALL_REPORTED", "open")
    assert alert.reason == 'Check-in: answers.fall == "Yes"'


def test_check_in_without_a_fall_opens_no_alert(client, db, sign_in, patient_user):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    send_check_in(client)
    send_check_in(client, {**CHECK_IN, "client_id": "checkin-2", "answers": {"tremor": "Severe"}})

    assert db.scalars(select(Alert)).all() == []


def test_check_in_sent_twice_opens_one_alert(client, db, sign_in, patient_user):
    enrolled_parkinsons_patient(client, db, sign_in, patient_user)

    send_check_in(client, FALL)
    send_check_in(client, FALL)

    assert db.scalar(select(func.count()).select_from(Alert)) == 1


@pytest.mark.parametrize("when, answers, fires", [
    ('answers.fall == "Yes"', {"fall": "Yes"}, True),
    ('answers.fall == "Yes"', {"fall": "No"}, False),
    ('answers.fall == "Yes"', {}, False),  # skipped
    ("fall == yes", {"fall": True}, True),
    ("fall == yes", {"fall": False}, False),
    ("fall == yes", {}, False),  # skipped
    ("answers.fall == yes", {"fall": True}, True),
    ("tremor >= 2", {"tremor": 3}, True),
    ("tremor >= 2", {"tremor": 1}, False),
    ("tremor == yes", {"tremor": 1}, False),  # a number against yes
    ("glucose_mg_dl > 300", {"fall": True}, False),  # a reading, not an answer
    ("fall == yes and tremor > 2", {"fall": True, "tremor": 3}, False),  # the phone reads "and"; here it never fires
])
def test_safety_rules_on_check_in_answers(when, answers, fires):
    pack = {"safety_rules": [{"id": "RULE", "when": when}]}

    assert bool(fired_rules(pack, answers)) is fires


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

    [listed] = response.json()["prescriptions"]
    assert listed["id"] == str(medicine.id)
    assert listed["name"] == "Levodopa/Carbidopa"
    assert listed["times"] == ["08:00", "20:00"]
    assert listed["prescribed_by"] == "nurse-uid-1"
    assert listed["updated_at"] is not None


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


# ---------- Dev sign-in ----------


def test_dev_token_signs_in_when_dev_auth_is_on(client, monkeypatch):
    monkeypatch.setattr(settings, "dev_auth", True)

    response = client.get("/v1/me/care-plan", headers={"Authorization": "Bearer dev-test1"})

    # Signed in, but not linked to a patient yet
    assert response.status_code == 403
    assert "isn't linked" in response.json()["detail"]


def test_dev_token_refused_when_dev_auth_is_off(client, monkeypatch):
    monkeypatch.setattr(settings, "dev_auth", False)

    def firebase_says_no(token):
        raise NOT_SIGNED_IN

    monkeypatch.setattr(auth, "verify_firebase_token", firebase_says_no)

    response = client.get("/v1/me/care-plan", headers={"Authorization": "Bearer dev-test1"})

    assert response.status_code == 401


# ---------- Care plan additions ----------


def enrolled(client, db, sign_in, user, conditions=("parkinsons",)):
    patient, code = make_patient(db, conditions=list(conditions))
    sign_in(user)
    assert client.post("/v1/enroll", json={"code": code}).status_code == 200
    db.refresh(patient)
    return patient


def test_care_plan_has_care_team_appointments_and_watch_settings(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    patient.enrollment.care_team = [{"doctor": "Dr. Priya Raman", "hospital": "CRMC"}]
    patient.enrollment.watch_settings = {"rate_hz": 50, "wrist": "left"}
    db.add(Appointment(
        patient_id=patient.id,
        start=datetime(2026, 11, 20, 15, 30, tzinfo=UTC),
        end=datetime(2026, 11, 20, 16, 0, tzinfo=UTC),
        type="video",
        with_whom="Dr. Priya Raman",
        video_url="https://meet.example.com/abc",
    ))
    db.commit()

    plan = client.get("/v1/me/care-plan").json()

    assert plan["care_team"] == [{"doctor": "Dr. Priya Raman", "hospital": "CRMC"}]
    [appointment] = plan["appointments"]
    assert appointment["id"].startswith("apt_")
    assert appointment["start"] == "2026-11-20T15:30:00Z"
    assert appointment["with"] == "Dr. Priya Raman"
    assert appointment["status"] == "confirmed"
    # The care team's changes, over the app's defaults
    assert plan["settings"]["watch"] == {
        "rate_hz": 50, "chunk_minutes": 10, "from": "06:00", "to": "23:00", "wrist": "left"
    }
    assert plan["settings"]["sync_interval_minutes"] == 60


def test_watch_settings_only_for_parkinsons(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user, conditions=["heart_failure"])

    plan = client.get("/v1/me/care-plan").json()

    assert "watch" not in plan["settings"]


def test_care_plan_shows_only_own_appointments(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)
    other, _ = make_patient(db)
    db.add(Appointment(
        patient_id=other.id,
        start=datetime(2026, 11, 20, 15, 30, tzinfo=UTC),
        end=datetime(2026, 11, 20, 16, 0, tzinfo=UTC),
        type="in_person",
    ))
    db.commit()

    assert client.get("/v1/me/care-plan").json()["appointments"] == []


# ---------- Messages ----------


def add_messages(db, patient, count):
    rows = [Message(patient_id=patient.id, type="review", title=f"Message {n}", body="") for n in range(count)]
    db.add_all(rows)
    db.commit()
    return rows


def test_messages_after_an_id_oldest_first(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    first, second, third = add_messages(db, patient, 3)

    everything = client.get("/v1/me/messages").json()
    newer = client.get("/v1/me/messages", params={"after": f"msg_{first.id}"}).json()

    assert [m["title"] for m in everything["messages"]] == ["Message 0", "Message 1", "Message 2"]
    assert [m["id"] for m in newer["messages"]] == [f"msg_{second.id}", f"msg_{third.id}"]
    assert newer["has_more"] is False


def test_messages_come_50_at_a_time(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    rows = add_messages(db, patient, 52)

    page = client.get("/v1/me/messages", params={"after": f"msg_{rows[0].id}"}).json()
    newest = client.get("/v1/me/messages").json()

    assert len(page["messages"]) == 50
    assert page["has_more"] is True
    # Without after: the newest 50
    assert newest["messages"][-1]["title"] == "Message 51"
    assert len(newest["messages"]) == 50


def test_messages_are_only_your_own(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)
    other, _ = make_patient(db)
    add_messages(db, other, 2)

    assert client.get("/v1/me/messages").json()["messages"] == []


# ---------- Lab results ----------

PDF = b"%PDF-1.4 test report"


def add_lab(db, patient, file=PDF):
    lab = LabResult(
        patient_id=patient.id,
        test_name="Vitamin B12",
        value=310,
        unit="pg/mL",
        reference_range="200 to 900",
        flag="normal",
        collected_on=date(2026, 10, 20),
        file=file,
    )
    db.add(lab)
    db.commit()
    return lab


def test_labs_listed_with_their_file(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    lab = add_lab(db, patient)

    [listed] = client.get("/v1/me/labs").json()["labs"]
    file = client.get(f"/v1/me/labs/lab_{lab.id}/file")

    assert listed["id"] == f"lab_{lab.id}"
    assert listed["has_file"] is True
    assert listed["collected_on"] == "2026-10-20"
    assert file.status_code == 200
    assert file.headers["content-type"] == "application/pdf"
    assert file.content == PDF


def test_lab_without_file_is_404(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    lab = add_lab(db, patient, file=None)

    assert client.get("/v1/me/labs").json()["labs"][0]["has_file"] is False
    assert client.get(f"/v1/me/labs/lab_{lab.id}/file").status_code == 404


def test_someone_elses_lab_is_hidden(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)
    other, _ = make_patient(db)
    lab = add_lab(db, other)

    assert client.get("/v1/me/labs").json()["labs"] == []
    assert client.get(f"/v1/me/labs/lab_{lab.id}/file").status_code == 404


# ---------- Requests ----------

REQUEST = {
    "client_id": "request-1",
    "type": "urgent_appointment",
    "reason": "Dizzy after my morning dose",
    "preferred_times": ["2026-11-15T14:00:00Z"],
}


def test_request_created_then_listed(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    created = client.post("/v1/me/requests", json=REQUEST)
    listed = client.get("/v1/me/requests").json()["requests"]

    assert created.status_code == 201
    assert created.json()["status"] == "open"
    assert listed[0]["request_id"] == created.json()["request_id"]
    assert listed[0]["type"] == "urgent_appointment"
    assert listed[0]["appointment_id"] is None


def test_same_request_sent_twice_is_stored_once(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    first = client.post("/v1/me/requests", json=REQUEST)
    again = client.post("/v1/me/requests", json=REQUEST)

    assert again.status_code == 200
    assert again.json()["request_id"] == first.json()["request_id"]
    assert db.scalar(select(func.count(PatientRequest.id))) == 1


def test_request_type_and_reason_checked(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    wrong_type = client.post("/v1/me/requests", json={**REQUEST, "type": "refill"})
    blank = client.post("/v1/me/requests", json={**REQUEST, "client_id": "r2", "reason": "   "})
    too_many_times = client.post(
        "/v1/me/requests", json={**REQUEST, "client_id": "r3", "preferred_times": [REQUEST["preferred_times"][0]] * 4}
    )

    assert wrong_type.status_code == 422
    assert blank.status_code == 422
    assert too_many_times.status_code == 422


def test_requests_are_only_your_own(client, db, sign_in, patient_user, other_patient_user):
    enrolled(client, db, sign_in, patient_user)
    client.post("/v1/me/requests", json=REQUEST)

    enrolled(client, db, sign_in, other_patient_user)

    assert client.get("/v1/me/requests").json()["requests"] == []
    # The same client id from another patient is a new request
    assert client.post("/v1/me/requests", json=REQUEST).status_code == 201


# ---------- Profile ----------


def test_profile_change_bumps_the_version(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    changed = client.patch("/v1/me/profile", json={"phone": "(617) 555-0199"})
    same_again = client.patch("/v1/me/profile", json={"phone": "(617) 555-0199"})

    assert changed.status_code == 200
    assert changed.json() == {
        "patient": {"first_name": "Test", "preferred_name": None, "phone": "(617) 555-0199", "email": None},
        "version": 2,
    }
    # Nothing changed the second time
    assert same_again.json()["version"] == 2
    assert db.scalar(select(func.count(ProfileChange.id))) == 1


def test_profile_only_takes_its_own_fields(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    assert client.patch("/v1/me/profile", json={"full_name": "Someone Else"}).status_code == 422
    assert client.patch("/v1/me/profile", json={"phone": None}).status_code == 422


# ---------- Stop sharing ----------


def test_stop_sharing_ends_monitoring(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    client.post("/v1/me/push-token", json={"push_token": "test-phone-token-123"})

    stopped = client.post("/v1/me/stop-sharing", json={"reason": "patient_choice"})
    after = client.get("/v1/me/care-plan")

    assert stopped.status_code == 204
    assert after.status_code == 403
    assert after.json()["detail"] == "Monitoring for this account has ended."
    db.refresh(patient.enrollment)
    assert patient.enrollment.status == "ended"
    assert patient.enrollment.end_reason == "patient_choice"
    assert patient.enrollment.push_token is None


# ---------- client_id on responses and doses ----------


def test_same_response_sent_twice_is_stored_once(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    first = send_check_in(client)
    again = send_check_in(client)

    assert again.status_code == 201
    assert again.json()["id"] == first.json()["id"]
    assert db.scalar(select(func.count(QuestionnaireResponse.id))) == 1


def test_same_dose_sent_twice_is_stored_once(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)
    dose = {"medicine_id": str(medicine.id), "taken_at": 1760900000, "client_id": f"dose:1:{medicine.id}:2026-10-19:08:00"}

    client.post("/v1/me/doses", json={"doses": [dose]})
    again = client.post("/v1/me/doses", json={"doses": [dose, dose]})

    assert again.status_code == 201
    assert again.json()["saved"] == 2
    assert db.scalar(select(func.count(DoseEvent.id))) == 1



# ---- Logged doses: corrections, skipped, undone ------------------------------------------------

def dose_id(medicine):
    return f"dose:1:{medicine.id}:2026-10-19:08:00"


def test_a_dose_sent_again_with_a_new_time_corrects_it(client, db, sign_in, patient_user):
    """The patient tapped Taken at 9:30, then said they took it at 8:00: the model must see 8:00."""
    patient = enrolled(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)
    first = {"medicine_id": str(medicine.id), "client_id": dose_id(medicine), "taken_at": "2026-10-19T09:30:00Z"}
    fixed = {**first, "taken_at": "2026-10-19T08:00:00Z", "scheduled_for": "2026-10-19T08:00:00Z"}

    client.post("/v1/me/doses", json={"doses": [first]})
    response = client.post("/v1/me/doses", json={"doses": [fixed]})

    assert response.status_code == 201
    dose = db.scalars(select(DoseEvent)).one()
    db.refresh(dose)
    assert dose.taken_at.astimezone(UTC) == datetime(2026, 10, 19, 8, 0, tzinfo=UTC)
    assert dose.scheduled_for.astimezone(UTC) == datetime(2026, 10, 19, 8, 0, tzinfo=UTC)


def test_undone_removes_the_dose(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)
    taken = {"medicine_id": str(medicine.id), "client_id": dose_id(medicine), "taken_at": "2026-10-19T08:00:00Z"}

    client.post("/v1/me/doses", json={"doses": [taken]})
    response = client.post("/v1/me/doses", json={"doses": [{**taken, "status": "undone"}]})

    assert response.status_code == 201
    assert db.scalar(select(func.count(DoseEvent.id))) == 0


def test_a_skipped_dose_is_kept_without_a_time_and_can_be_taken_after_all(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)
    skipped = {"medicine_id": str(medicine.id), "client_id": dose_id(medicine), "status": "skipped",
               "taken_at": "2026-10-19T08:00:00Z"}   # ignored: a skipped dose has no time taken

    client.post("/v1/me/doses", json={"doses": [skipped]})
    dose = db.scalars(select(DoseEvent)).one()
    assert (dose.status, dose.taken_at) == ("skipped", None)

    client.post("/v1/me/doses", json={"doses": [{**skipped, "status": "taken", "taken_at": "2026-10-19T08:40:00Z"}]})
    db.refresh(dose)
    assert dose.status == "taken"
    assert db.scalar(select(func.count(DoseEvent.id))) == 1


def test_in_one_batch_the_last_word_wins(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)
    taken = {"medicine_id": str(medicine.id), "client_id": dose_id(medicine), "taken_at": "2026-10-19T08:00:00Z"}

    client.post("/v1/me/doses", json={"doses": [taken, {**taken, "status": "undone"}, {**taken, "taken_at": "2026-10-19T08:20:00Z"}]})

    dose = db.scalars(select(DoseEvent)).one()
    assert dose.taken_at.astimezone(UTC) == datetime(2026, 10, 19, 8, 20, tzinfo=UTC)


@pytest.mark.parametrize("dose", [
    {"status": "taken"},                       # taken, but when?
    {"status": "undone", "client_id": None},   # undo which dose?
    {"status": "lost", "taken_at": "2026-10-19T08:00:00Z"},
])
def test_a_dose_must_say_what_it_needs(client, db, sign_in, patient_user, dose):
    patient = enrolled(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)

    response = client.post("/v1/me/doses", json={"doses": [{"medicine_id": str(medicine.id), **dose}]})

    assert response.status_code == 422


def test_a_skipped_dose_is_never_counted_as_taken(client, db, sign_in, patient_user):
    """The portal's day (and so its adherence) and the model's inputs read taken doses only."""
    from zoneinfo import ZoneInfo

    from app.routers.staff_live import dose_slots
    patient = enrolled(client, db, sign_in, patient_user)
    medicine = add_medicine(db, patient)
    medicine.started_at = datetime(2026, 10, 1, tzinfo=UTC)
    db.commit()
    client.post("/v1/me/doses", json={"doses": [
        {"medicine_id": str(medicine.id), "client_id": dose_id(medicine), "status": "skipped"},
        {"medicine_id": str(medicine.id), "client_id": "dose:1:evening", "taken_at": "2026-10-19T20:05:00Z"},
    ]})

    slots = dose_slots(db, patient.id, date(2026, 10, 19), ZoneInfo("UTC"), datetime(2026, 10, 20, tzinfo=UTC))

    assert [(s.scheduled_for, s.taken_at is not None) for s in slots] == [("08:00", False), ("20:00", True)]


# ---------- Readings and predictions ----------

READINGS = [
    {"client_id": "r1", "metric": "steps", "start": "2026-11-14T13:00:00Z", "end": "2026-11-14T13:15:00Z",
     "value": 420, "unit": "count"},
    {"client_id": "r2", "metric": "heart_rate", "start": "2026-11-14T13:00:00Z", "end": "2026-11-14T13:15:00Z",
     "avg": 78, "min": 70, "max": 96, "count": 180, "unit": "bpm"},
    {"client_id": "r3", "metric": "resting_heart_rate", "time": "2026-11-14T13:00:00Z", "value": 61, "unit": "bpm"},
    {"client_id": "r4", "metric": "sleep_session", "start": "2026-11-14T03:40:00Z", "end": "2026-11-14T11:05:00Z",
     "stages_min": {"deep": 62, "light": 210, "rem": 80, "awake": 25}, "wake_count": 4},
    {"client_id": "r5", "metric": "blood_glucose", "time": "2026-11-14T13:05:00Z", "value": 182, "unit": "mg/dL",
     "meal": "after_meal", "entry": "manual"},
    {"client_id": "r6", "metric": "blood_pressure", "time": "2026-11-14T12:30:00Z", "systolic": 138,
     "diastolic": 88, "unit": "mmHg"},
    {"client_id": "r7", "metric": "weight", "time": "2026-11-14T12:30:00Z", "value": 82.5, "unit": "kg"},
]


def test_readings_saved_and_bad_ones_listed(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    batch = READINGS + [
        {"client_id": "r8", "metric": "mood", "time": "2026-11-14T12:30:00Z", "value": 3},
        {"client_id": "r9", "metric": "steps", "start": "2026-11-14T13:00:00Z", "value": 10},
        {"client_id": "r10", "metric": "blood_pressure", "time": "2026-11-14T12:30:00Z", "systolic": 120},
    ]

    response = client.post("/v1/me/readings", json={"readings": batch})

    assert response.status_code == 201
    assert response.json() == {
        "accepted": 7,
        "rejected": [
            {"index": 7, "client_id": "r8", "code": "UNKNOWN_METRIC"},
            {"index": 8, "client_id": "r9", "code": "MISSING_FIELD"},
            {"index": 9, "client_id": "r10", "code": "MISSING_FIELD"},
        ],
    }
    glucose = db.scalar(select(Reading).where(Reading.metric == "blood_glucose"))
    assert glucose.patient_id == patient.id
    assert glucose.payload["meal"] == "after_meal"
    assert glucose.time == datetime(2026, 11, 14, 13, 5, tzinfo=UTC)


def test_same_readings_sent_twice_are_stored_once(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    client.post("/v1/me/readings", json={"readings": READINGS})
    again = client.post("/v1/me/readings", json={"readings": READINGS + [READINGS[0]]})

    assert again.json()["accepted"] == 8
    assert db.scalar(select(func.count(Reading.id))) == len(READINGS)


def test_readings_kept_apart_per_patient(client, db, sign_in, patient_user, other_patient_user):
    enrolled(client, db, sign_in, patient_user)
    client.post("/v1/me/readings", json={"readings": READINGS})

    enrolled(client, db, sign_in, other_patient_user)
    client.post("/v1/me/readings", json={"readings": READINGS})

    # The same client ids from another patient are their own readings
    assert db.scalar(select(func.count(Reading.id))) == 2 * len(READINGS)


def test_at_most_500_readings_per_call(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    response = client.post("/v1/me/readings", json={"readings": [READINGS[2]] * 501})

    assert response.status_code == 422


PREDICTION = {
    "client_id": "p1",
    "model_id": "parkinsons-risk-demo-v1",
    "pack_id": "parkinsons",
    "made_at": "2026-11-20T18:15:00Z",
    "inputs": [0.07, 0.06, 0.17, 0.12, 0.011, 0.014, 0.157],
    "output": [0.11],
    "nudged": False,
    "latency_ms": 3,
}


def test_predictions_saved_once(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)

    first = client.post("/v1/me/predictions", json={"predictions": [PREDICTION]})
    again = client.post("/v1/me/predictions", json={"predictions": [PREDICTION, {"client_id": "p2"}]})

    assert first.status_code == 201
    assert first.json() == {"accepted": 1, "rejected": []}
    assert again.json()["rejected"] == [{"index": 1, "client_id": "p2", "code": "MISSING_FIELD"}]
    saved = db.scalars(select(Prediction)).one()
    assert saved.patient_id == patient.id
    assert saved.output == [0.11]


def test_prediction_keeps_the_hour_it_scored(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    client.post("/v1/me/predictions", json={"predictions": [
        {**PREDICTION, "hour_start": "2026-11-20T17:00:00Z"},
        {**PREDICTION, "client_id": "p2"},
    ]})

    saved = {p.client_id: p for p in db.scalars(select(Prediction))}
    assert saved["p1"].hour_start == datetime(2026, 11, 20, 17, tzinfo=UTC)
    assert saved["p2"].hour_start is None
    assert {p.source for p in saved.values()} == {"phone"}


def test_prediction_hour_must_be_on_the_hour(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    response = client.post("/v1/me/predictions", json={"predictions": [
        {**PREDICTION, "hour_start": "2026-11-20T17:17:00Z"},
    ]})

    assert response.json()["rejected"] == [{"index": 0, "client_id": "p1", "code": "NOT_ON_THE_HOUR"}]
    assert db.scalars(select(Prediction)).all() == []


@pytest.mark.parametrize("batch, good, bad", [
    ("readings", READINGS[6], {**READINGS[6], "client_id": "r8", "value": float("nan")}),
    ("predictions", PREDICTION, {**PREDICTION, "client_id": "p2", "inputs": [float("inf")] * 7}),
])
def test_nan_or_infinity_rejects_only_its_item(client, db, sign_in, patient_user, batch, good, bad):
    enrolled(client, db, sign_in, patient_user, conditions=("heart_failure",))

    # httpx won't write NaN, but Python's json does, as a phone could
    response = client.post(f"/v1/me/{batch}", content=json.dumps({batch: [good, bad]}),
                           headers={"content-type": "application/json"})

    assert response.status_code == 201
    assert response.json() == {"accepted": 1,
                               "rejected": [{"index": 1, "client_id": bad["client_id"], "code": "BAD_NUMBER"}]}


# ---------- Watch chunks ----------


def chunk_body(start_ms: int, xyz, rate_hz=100) -> dict:
    """A chunk upload as the app sends it, from an (n, 3) array of counts at 4096 per g."""
    data = encode_chunk(start_ms, rate_hz, 4096, xyz)
    start = datetime.fromtimestamp(start_ms / 1000, UTC)
    return {
        "client_id": f"watch:{start_ms}:{rate_hz}:{len(xyz)}",
        "start": start.isoformat(),
        "end": (start + timedelta(seconds=len(xyz) / rate_hz)).isoformat(),
        "start_ms": start_ms,
        "rate_hz": rate_hz,
        "units": "g",
        "counts_per_g": 4096,
        "samples": len(xyz),
        "wrist": "most_affected",
        "worn_minutes": round(len(xyz) / rate_hz / 60),
        "format": "CLA1+gzip",
        "sha256": hashlib.sha256(data).hexdigest(),
        "data": base64.b64encode(data).decode(),
    }


def watch_chunk(samples=600, start_ms=1761379200000, still=True):
    # Lying still: 1 g straight down on z
    xyz = [[0, 0, 4096] if still else [n % 50, -n % 30, 4096] for n in range(samples)]
    return chunk_body(start_ms, np.array(xyz))


def test_watch_chunk_saved_with_its_bytes(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)
    chunk = watch_chunk()

    response = client.post("/v1/me/watch-chunks", json=chunk)

    assert response.status_code == 201
    assert response.json()["client_id"] == chunk["client_id"]
    saved = db.get(WatchChunk, UUID(response.json()["id"]))
    assert saved.patient_id == patient.id
    assert saved.data == base64.b64decode(chunk["data"])
    assert saved.mean_magnitude_g == pytest.approx(1.0)


def test_same_watch_chunk_sent_twice_is_stored_once(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)
    chunk = watch_chunk()

    first = client.post("/v1/me/watch-chunks", json=chunk)
    again = client.post("/v1/me/watch-chunks", json=chunk)

    assert again.status_code == 201
    assert again.json()["id"] == first.json()["id"]
    assert db.scalar(select(func.count(WatchChunk.id))) == 1


def test_watch_chunk_must_match_its_sha256_and_samples(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)
    chunk = watch_chunk()

    wrong_sha = client.post("/v1/me/watch-chunks", json={**chunk, "sha256": "0" * 64})
    wrong_count = client.post("/v1/me/watch-chunks", json={**chunk, "samples": 601})
    not_a_chunk = b"just some bytes"
    not_cla1 = client.post("/v1/me/watch-chunks", json={
        **chunk,
        "sha256": hashlib.sha256(not_a_chunk).hexdigest(),
        "data": base64.b64encode(not_a_chunk).decode(),
    })

    assert wrong_sha.status_code == 422
    assert wrong_count.status_code == 422
    assert not_cla1.status_code == 422


def test_watch_chunks_only_for_parkinsons(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user, conditions=["heart_failure"])

    assert client.post("/v1/me/watch-chunks", json=watch_chunk()).status_code == 403


# ---------- Wrist hours ----------

HOUR = datetime(2026, 10, 25, 8, tzinfo=UTC)


def ms(moment: datetime) -> int:
    return round(moment.timestamp() * 1000)


def at(minutes: float) -> int:
    """This many minutes after HOUR, in ms since 1970."""
    return ms(HOUR + timedelta(minutes=minutes))


def counts(kind: str, seconds: float, rate_hz=100) -> np.ndarray:
    """Lying still (1 g straight down on z), or moving like walking."""
    t = np.arange(round(seconds * rate_hz)) / rate_hz
    if kind == "still":
        g = np.column_stack([0 * t, 0 * t, 1 + 0 * t])
    else:
        g = np.column_stack([0.3 * np.sin(2 * np.pi * 0.9 * t), 0.15 * np.sin(2 * np.pi * 1.7 * t),
                             1 + 0.25 * np.sin(2 * np.pi * 1.8 * t)])
    return np.round(g * 4096).astype(np.int16)


def send(client, start_ms: int, kind="moving", seconds=60, rate_hz=100):
    response = client.post("/v1/me/watch-chunks", json=chunk_body(start_ms, counts(kind, seconds, rate_hz), rate_hz))
    assert response.status_code == 201


def wrist_hours(db) -> dict:
    db.expire_all()
    return {as_utc(hour.hour_start): hour for hour in db.scalars(select(WristHour))}


def test_hour_fills_in_as_chunks_arrive(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    send(client, at(0), seconds=120)
    first = wrist_hours(db)[HOUR]
    first_counts = (first.chunk_count, first.valid_seconds, first.status)
    send(client, at(2), seconds=120)

    hour = wrist_hours(db)[HOUR]
    assert first_counts == (1, 120, "ok")
    assert (hour.chunk_count, hour.valid_seconds, hour.n_gaps, hour.status) == (2, 240, 0, "ok")
    assert (hour.worn, hour.worn_seconds, hour.wrist, hour.feature_spec_version) == (True, 240, "most_affected", 3)


def test_hour_is_filtered_whole_as_mlmodel_does(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    send(client, at(0), seconds=120)
    send(client, at(5), seconds=120)

    hour = wrist_hours(db)[HOUR]
    joined = np.concatenate([counts("moving", 120), counts("moving", 120)]) / 4096
    assert {name: getattr(hour, name) for name in FEATURE_NAMES} == pytest.approx(hour_features(joined))
    assert hour.n_gaps == 1


def test_chunk_across_the_hour_counts_in_both(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    send(client, at(-1), seconds=120)

    hours = wrist_hours(db)
    assert sorted(hours) == [HOUR - timedelta(hours=1), HOUR]
    assert [(h.chunk_count, h.valid_seconds) for h in hours.values()] == [(1, 60), (1, 60)]


def test_chunk_sent_twice_counts_once(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)
    chunk = chunk_body(at(0), counts("moving", 60))

    client.post("/v1/me/watch-chunks", json=chunk)
    client.post("/v1/me/watch-chunks", json=chunk)

    [hour] = wrist_hours(db).values()
    assert (hour.chunk_count, hour.valid_seconds) == (1, 60)


def test_long_stillness_means_not_worn(client, db, sign_in, patient_user, monkeypatch):
    monkeypatch.setattr(settings, "wrist_nonwear_minutes", 2)
    enrolled(client, db, sign_in, patient_user)

    send(client, at(0), "still", seconds=180)

    hour = wrist_hours(db)[HOUR]
    assert (hour.worn, hour.worn_seconds, hour.valid_seconds) == (False, 0, 180)
    assert hour.still_fraction == 1.0


def test_short_stillness_like_sleep_stays_worn(client, db, sign_in, patient_user, monkeypatch):
    monkeypatch.setattr(settings, "wrist_nonwear_minutes", 2)
    enrolled(client, db, sign_in, patient_user)

    send(client, at(0), "moving")
    send(client, at(1), "still")
    send(client, at(2), "moving")

    hour = wrist_hours(db)[HOUR]
    assert (hour.worn, hour.worn_seconds) == (True, 180)


def test_stillness_running_into_the_next_hour_updates_both(client, db, sign_in, patient_user, monkeypatch):
    monkeypatch.setattr(settings, "wrist_nonwear_minutes", 2)
    enrolled(client, db, sign_in, patient_user)
    before = HOUR - timedelta(hours=1)

    send(client, at(-1), "still")
    worn_with_one_minute = wrist_hours(db)[before].worn
    send(client, at(0), "still")

    hours = wrist_hours(db)
    assert worn_with_one_minute is True
    assert (hours[before].worn, hours[HOUR].worn) == (False, False)


def test_still_stretch_broken_by_a_gap_stays_worn(client, db, sign_in, patient_user, monkeypatch):
    monkeypatch.setattr(settings, "wrist_nonwear_minutes", 2)
    enrolled(client, db, sign_in, patient_user)

    send(client, at(0), "still", seconds=70)
    send(client, at(1.5), "still", seconds=70)

    assert wrist_hours(db)[HOUR].worn is True


def test_hour_with_too_little_data_has_no_features(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    send(client, at(0), seconds=30)

    hour = wrist_hours(db)[HOUR]
    assert (hour.status, hour.valid_seconds, hour.move_mean) == ("insufficient_data", 30, None)


def test_hour_at_another_rate_is_not_worked_out(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)

    send(client, at(0), seconds=120, rate_hz=50)

    hour = wrist_hours(db)[HOUR]
    assert (hour.status, hour.valid_seconds, hour.worn, hour.move_mean) == ("unsupported_rate", 0, None, None)


def test_wrist_hours_gives_the_phone_finished_hours(client, db, sign_in, patient_user):
    enrolled(client, db, sign_in, patient_user)
    this_hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    for hours_ago in (2, 1, 0):
        send(client, ms(this_hour - timedelta(hours=hours_ago)))

    last = client.get("/v1/me/wrist-hours").json()["hours"]
    since = client.get("/v1/me/wrist-hours", params={"since": (this_hour - timedelta(hours=2)).isoformat()}).json()

    assert [datetime.fromisoformat(h["hour_start"]) for h in last] == [this_hour - timedelta(hours=1)]
    assert last[0]["status"] == "ok" and last[0]["worn"] is True
    assert set(last[0]["features"]) == set(FEATURE_NAMES)
    assert [datetime.fromisoformat(h["hour_start"]) for h in since["hours"]] == [
        this_hour - timedelta(hours=2), this_hour - timedelta(hours=1),
    ]


def test_wrist_hours_are_only_the_patients_own(client, db, sign_in, patient_user, other_patient_user):
    enrolled(client, db, sign_in, patient_user)
    send(client, ms(datetime.now(UTC) - timedelta(hours=2)))

    enrolled(client, db, sign_in, other_patient_user)

    assert client.get("/v1/me/wrist-hours").json() == {"hours": []}


# ---------- Phone model ----------


@pytest.fixture
def demo_models(tmp_path, monkeypatch, db):
    """Two small stand-in model files, in place of the real models folder,
    registered as scripts/seed_models.py does: v1 active, v2 a candidate."""
    for version in (1, 2):
        (tmp_path / f"parkinsons-risk-demo-v{version}.tflite").write_bytes(b"TFL3 demo model " + bytes([version]))
    monkeypatch.setattr(phone_models, "MODELS_DIR", tmp_path)
    for entry, status, rollout_percent in phone_models.DEMO_MODELS:
        phone_models.register_model(db, entry, status, rollout_percent)
    return tmp_path


def set_rollout(db, model_id, status, rollout_percent):
    model = db.get(ModelVersion, model_id)
    model.status, model.rollout_percent = status, rollout_percent
    db.commit()


def test_parkinsons_patient_gets_the_demo_model(client, db, sign_in, patient_user, demo_models):
    enrolled(client, db, sign_in, patient_user)

    [model] = client.get("/v1/me/models").json()["models"]
    file = client.get(model["file"])

    assert model["model_id"] == "parkinsons-risk-demo-v1"
    assert len(model["test_cases"]) == 2
    assert file.status_code == 200
    assert file.headers["x-model-sha256"] == model["sha256"] == hashlib.sha256(file.content).hexdigest()
    assert model["size_bytes"] == len(file.content)


def test_rollout_keeps_the_previous_model_downloadable(client, db, sign_in, patient_user, demo_models):
    patient = enrolled(client, db, sign_in, patient_user)
    patient.enrollment.model_id = "parkinsons-risk-demo-v2"
    patient.enrollment.previous_model_id = "parkinsons-risk-demo-v1"
    db.commit()

    [model] = client.get("/v1/me/models").json()["models"]

    assert model["model_id"] == "parkinsons-risk-demo-v2"
    assert client.get("/v1/me/models/parkinsons-risk-demo-v1/file").status_code == 200
    assert client.get("/v1/me/models/diabetes-spike-v1/file").status_code == 404


def test_no_model_without_a_pack_that_has_one(client, db, sign_in, patient_user, demo_models):
    enrolled(client, db, sign_in, patient_user, conditions=["heart_failure"])

    assert client.get("/v1/me/models").json()["models"] == []
    assert client.get("/v1/me/models/parkinsons-risk-demo-v1/file").status_code == 404


def test_canary_patient_gets_it_and_can_go_back(client, db, sign_in, patient_user, demo_models):
    enrolled(client, db, sign_in, patient_user)
    set_rollout(db, "parkinsons-risk-demo-v2", "canary", 100)

    [on_canary] = client.get("/v1/me/models").json()["models"]
    active_file = client.get("/v1/me/models/parkinsons-risk-demo-v1/file")
    set_rollout(db, "parkinsons-risk-demo-v2", "canary", 0)
    [after_rollback] = client.get("/v1/me/models").json()["models"]

    assert on_canary["model_id"] == "parkinsons-risk-demo-v2"
    assert active_file.status_code == 200
    assert after_rollback["model_id"] == "parkinsons-risk-demo-v1"


def test_canary_share_is_the_same_patients_every_time():
    patients = [UUID(int=n) for n in range(2000)]

    def share(percent):
        return {p for p in patients if phone_models.rollout_bucket(p, "parkinsons-risk-demo-v2") < percent}

    assert share(10) == share(10)
    assert share(10) <= share(20)
    assert 0.07 < len(share(10)) / len(patients) < 0.13


def test_retired_model_is_not_offered(client, db, sign_in, patient_user, demo_models):
    enrolled(client, db, sign_in, patient_user)
    set_rollout(db, "parkinsons-risk-demo-v1", "retired", 0)

    assert client.get("/v1/me/models").json()["models"] == []
    assert client.get("/v1/me/models/parkinsons-risk-demo-v1/file").status_code == 404

    set_rollout(db, "parkinsons-risk-demo-v2", "active", 100)
    [model] = client.get("/v1/me/models").json()["models"]
    assert model["model_id"] == "parkinsons-risk-demo-v2"


def test_registering_a_model_again_keeps_its_rollout(db, demo_models):
    set_rollout(db, "parkinsons-risk-demo-v2", "canary", 10)

    for entry, status, rollout_percent in phone_models.DEMO_MODELS:
        phone_models.register_model(db, entry, status, rollout_percent)

    db.expire_all()
    v2 = db.get(ModelVersion, "parkinsons-risk-demo-v2")
    assert db.scalar(select(func.count()).select_from(ModelVersion)) == 2
    assert (v2.status, v2.rollout_percent) == ("canary", 10)


def test_training_statistics_added_from_next_to_the_model_file(db, demo_models):
    set_rollout(db, "parkinsons-risk-demo-v1", "canary", 10)
    stats = {"rows": 2, "features": {"move_mean": {"mean": 0.05, "std": 0.01, "edges": [0.05], "shares": [0.5, 0.5]}}}
    (demo_models / "parkinsons-risk-demo-v1.stats.json").write_text(json.dumps(stats))

    for entry, status, rollout_percent in phone_models.DEMO_MODELS:
        phone_models.register_model(db, entry, status, rollout_percent)

    db.expire_all()
    v1, v2 = db.get(ModelVersion, "parkinsons-risk-demo-v1"), db.get(ModelVersion, "parkinsons-risk-demo-v2")
    assert (v1.training_stats, v1.status, v1.rollout_percent) == (stats, "canary", 10)
    assert v2.training_stats is None


def test_model_without_a_file_is_not_registered(db, tmp_path, monkeypatch):
    monkeypatch.setattr(phone_models, "MODELS_DIR", tmp_path)
    entry, status, rollout_percent = phone_models.DEMO_MODELS[0]

    assert phone_models.register_model(db, entry, status, rollout_percent) is None
    assert db.get(ModelVersion, entry["model_id"]) is None


def test_model_status_saved(client, db, sign_in, patient_user):
    patient = enrolled(client, db, sign_in, patient_user)

    response = client.post("/v1/me/models/status", json={
        "model_id": "parkinsons-risk-demo-v2",
        "status": "rejected",
        "reason": "TEST_CASE_FAILED",
        "previous_model_id": "parkinsons-risk-demo-v1",
        "app_version": "1.0.0",
        "at": "2026-11-20T14:02:00Z",
    })

    assert response.status_code == 204
    saved = db.scalars(select(ModelStatus)).one()
    assert saved.patient_id == patient.id
    assert saved.reason == "TEST_CASE_FAILED"
