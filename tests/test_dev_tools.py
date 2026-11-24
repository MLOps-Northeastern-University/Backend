"""The /dev page and its forms. CI doesn't turn DEV_TOOLS on, so the tests
add the page to the app themselves."""
from datetime import date
from urllib.parse import parse_qs, urlparse

import pytest
from sqlalchemy import select

from app.main import app
from app.models import LabResult, Message, ModelMetric, ModelVersion, Patient, Prescription
from app.routers import dev_tools
from tests.test_patient_app import at, chunk_body, counts

# app is the one FastAPI app every test module shares. app/main.py already adds the /dev routes when
# DEV_TOOLS is on (a laptop's .env can turn it on), so they are added here only when missing, never twice.
# The chunk helpers come from the patient app tests, so the watch data here is built the same way.
if not any(getattr(route, "path", "").startswith("/dev") for route in app.routes):
    app.include_router(dev_tools.router)

NEW_PATIENT = {
    "full_name": "Bahadur Washington",
    "conditions": "parkinsons",
    "phone": "(617) 555-0100",
    "age": "67",
    "sex": "male",
    "monitoring_days": "30",
}


def note(response) -> str:
    """The note a /dev form's 303 redirect carries back to the page in ?note=. The forms answer only with
    that redirect, so the tests post with follow_redirects=False and read what happened from the note."""
    return parse_qs(urlparse(response.headers["location"]).query)["note"][0]


@pytest.fixture
def made(client, db):
    """A patient made on the /dev page, and their one-time code."""
    response = client.post("/dev/patients", data=NEW_PATIENT, follow_redirects=False)
    patient = db.scalars(select(Patient)).one()
    return patient, note(response).split("Code: ")[1]


# The database keeps only a scrambled copy of the one-time code, so the page can show it only from the
# codes dict the router fills while the API runs. Until the phone enrolls, the patient stays pending.
def test_create_patient_shows_the_code(client, made):
    patient, code = made

    page = client.get("/dev").text

    assert "Bahadur Washington" in page
    assert code in page
    assert patient.enrollment.status == "pending"


# The message is sent before the phone has enrolled, and is still there for it afterwards. A
# checkin_request carries the action {"open": "checkin"}, which tells the app to open the check-in.
def test_message_form_reaches_the_phone(client, db, sign_in, patient_user, made):
    patient, code = made
    client.post("/dev/messages", data={
        "patient_id": str(patient.id), "type": "checkin_request", "title": "Please check in", "body": "Today",
    })
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})

    [message] = client.get("/v1/me/messages").json()["messages"]

    assert message["type"] == "checkin_request"
    assert message["action"] == {"open": "checkin"}


def test_lab_form_takes_a_pdf(client, db, made):
    patient, _ = made

    client.post(
        "/dev/labs",
        data={"patient_id": str(patient.id), "test_name": "Vitamin B12", "value": "310", "flag": "normal",
              "collected_on": "2026-10-20"},
        files={"file": ("b12.pdf", b"%PDF-1.4 report", "application/pdf")},
    )

    lab = db.scalars(select(LabResult)).one()
    assert lab.file == b"%PDF-1.4 report"
    assert lab.value == 310


def test_prescription_form_replaces_the_list(client, db, made):
    patient, _ = made

    client.post("/dev/prescription", data={
        "patient_id": str(patient.id),
        "medicines": "Levodopa/Carbidopa | 100/25 mg | 08:00 12:00\nRasagiline | 1 mg | 08:00",
    })

    names = {row.name for row in db.scalars(select(Prescription).where(Prescription.ended_at.is_(None)))}
    assert names == {"Levodopa/Carbidopa", "Rasagiline"}


# Answering "scheduled" with a time does three things the phone sees: the request's status, a new
# appointment in the care plan that the request points to, and a request_update message to the patient.
def test_answering_a_request_books_it_and_tells_the_patient(client, db, sign_in, patient_user, made):
    patient, code = made
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})
    request_id = client.post("/v1/me/requests", json={
        "client_id": "r1", "type": "appointment", "reason": "Check my dose",
    }).json()["request_id"]

    client.post("/dev/requests/answer", data={
        "patient_id": str(patient.id), "request_id": request_id, "status": "scheduled",
        "note": "Booked for 10:30", "appointment_start": "2026-11-16T10:30",
    })

    [answered] = client.get("/v1/me/requests").json()["requests"]
    assert answered["status"] == "scheduled"
    assert answered["appointment_id"] in [a["id"] for a in client.get("/v1/me/care-plan").json()["appointments"]]
    assert db.scalars(select(Message)).one().type == "request_update"


def test_end_monitoring_form(client, db, sign_in, patient_user, made):
    patient, code = made
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})

    client.post("/dev/end", data={"patient_id": str(patient.id)})

    assert client.get("/v1/me/care-plan").status_code == 403
    assert "ended" in client.get("/dev").text


def test_page_shows_alerts_from_check_ins(client, sign_in, patient_user, made):
    patient, code = made
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})
    client.post("/v1/me/responses", json={"condition": "parkinsons", "answered_at": 1760900000,
                                          "answers": {"fall": "Yes"}})

    page = client.get(f"/dev?p={patient.id}").text

    assert "Alerts for the care team" in page
    assert "FALL_REPORTED" in page


def test_page_shows_wrist_hours_from_watch_chunks(client, sign_in, patient_user, made):
    patient, code = made
    sign_in(patient_user)
    client.post("/v1/enroll", json={"code": code})
    client.post("/v1/me/watch-chunks", json=chunk_body(at(0), counts("moving", 120)))

    page = client.get(f"/dev?p={patient.id}").text

    assert "Wrist hours (worked out from the chunks)" in page
    assert "<td>120</td>" in page and "<td>ok</td>" in page


# Only the newest night is shown, so 0.4 from the night before must not appear. A row without a model_id
# is about the data (wrist hours, chunk delays), and is labelled "(the data)".
def test_page_shows_the_newest_night_of_model_metrics(client, db):
    db.add_all([
        ModelMetric(night=date(2026, 11, 13), model_id="parkinsons-risk-demo-v1", name="off_recall", value=0.4, count=9),
        ModelMetric(night=date(2026, 11, 14), model_id="parkinsons-risk-demo-v1", name="off_recall", value=0.75,
                    count=12),
        ModelMetric(night=date(2026, 11, 14), model_id=None, name="worn_hour_share", value=0.9, count=40),
    ])
    db.commit()

    page = client.get("/dev").text

    assert "Model metrics for 2026-11-14 (UTC)" in page
    assert "<td>0.75</td>" in page and "<td>0.4</td>" not in page
    assert "(the data)" in page


# The model form sets the patient's model outright, over any rollout. An id that isn't in the registry is
# refused, so a typo can't leave the phone asking for a model that doesn't exist. The row is made without a
# status, so it is a candidate, and model files aren't in git, so with no .tflite it shows "(file missing)".
def test_model_form_picks_from_the_registry(client, db, made):
    patient, _ = made
    db.add(ModelVersion(
        model_id="parkinsons-risk-demo-v2", family="parkinsons-risk", version=2, pack_id="parkinsons",
        feature_spec_version=3, inputs=[], output={}, test_cases=[],
        tflite_path="parkinsons-risk-demo-v2.tflite", sha256="0" * 64, size_bytes=1,
    ))
    db.commit()
    form = {"patient_id": str(patient.id)}

    unknown = client.post("/dev/model", data={**form, "model_id": "no-such-model"}, follow_redirects=False)
    chosen = client.post("/dev/model", data={**form, "model_id": "parkinsons-risk-demo-v2"}, follow_redirects=False)

    assert note(unknown) == "No such model."
    assert note(chosen) == "Model set to parkinsons-risk-demo-v2."
    db.refresh(patient.enrollment)
    assert patient.enrollment.model_id == "parkinsons-risk-demo-v2"
    assert "parkinsons-risk-demo-v2 (candidate) (file missing)" in client.get(f"/dev?p={patient.id}").text
