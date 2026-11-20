"""The appointment loop (app/routers/staff_appointments.py), driven end to end with DEV_AUTH tokens: the patient
asks in the app, the care team books it in the portal, and the app sees it in its care plan and requests."""
from datetime import UTC, datetime, timedelta

import pytest

from app.config import settings

DOCTOR = {"Authorization": "Bearer dev-staff:dr.rivera@mednova-hospital.org"}
NURSE = {"Authorization": "Bearer dev-staff:nurse.kim@mednova-hospital.org"}
PHONE = {"Authorization": "Bearer dev-phone-apt"}
NEW_PATIENT = {
    "full_name": "Maria Alvarez", "phone": "+1 555 0100", "age": 68, "sex": "female",
    "conditions": ["parkinsons"], "monitoring_days": 30,
}


@pytest.fixture(autouse=True)
def dev_auth_and_clinic(monkeypatch):
    monkeypatch.setattr(settings, "dev_auth", True)
    monkeypatch.setattr(settings, "clinic_name", "MedNova Movement Disorders Clinic")


def enrolled_patient(client) -> str:
    created = client.post("/v1/staff/patients", json=NEW_PATIENT, headers=DOCTOR).json()
    assert client.post("/v1/enroll", json={"code": created["one_time_code"]}, headers=PHONE).status_code == 200
    return created["patient_id"]


def soon(days=3, hour=15) -> datetime:
    return (datetime.now(UTC) + timedelta(days=days)).replace(hour=hour, minute=0, second=0, microsecond=0)


def ask(client, client_id, kind="appointment", reason="Stiff mornings"):
    body = {"client_id": client_id, "type": kind, "reason": reason, "preferred_times": [soon(2).isoformat()]}
    return client.post("/v1/me/requests", json=body, headers=PHONE).json()["request_id"]


def test_the_patient_asks_and_the_care_team_books_it(client):
    patient_id = enrolled_patient(client)
    plain = ask(client, "r-1")
    urgent = ask(client, "r-2", "urgent_appointment", "Falling more")
    ask(client, "r-3", "call_back", "Please call about the new dose")

    # The Appointments tab's queue: appointment requests only, urgent first
    queue = client.get("/v1/staff/appointment-requests", headers=NURSE).json()["requests"]
    assert [r["request_id"] for r in queue] == [urgent, plain]
    assert queue[0]["patient_name"] == "Maria Alvarez" and queue[0]["preferred_times"]
    # ...and not the Messages thread, which keeps the call back
    thread = client.get(f"/v1/staff/patients/{patient_id}/messages", headers=DOCTOR).json()["messages"]
    assert [m["body"] for m in thread] == ["Call back request: Please call about the new dose"]

    start = soon(2)
    answer = {"status": "scheduled", "note": "See you then.", "appointment": {"start": start.isoformat()}}
    booked = client.post(f"/v1/staff/patients/{patient_id}/requests/{urgent}/answer", json=answer, headers=NURSE)
    assert booked.status_code == 200
    apt = booked.json()["appointment"]
    assert booked.json()["status"] == "scheduled"
    assert apt["with_whom"] == "Dr Rivera"                              # the patient's doctor, not the nurse
    assert apt["location"] == "MedNova Movement Disorders Clinic"        # the clinic, by default
    assert apt["request_id"] == urgent
    assert datetime.fromisoformat(apt["end"]) - datetime.fromisoformat(apt["start"]) == timedelta(minutes=30)

    # The phone sees the booking in its care plan, and the request as scheduled with the note
    plan = client.get("/v1/me/care-plan", headers=PHONE).json()
    assert [a["id"] for a in plan["appointments"]] == [apt["appointment_id"]]
    mine = {r["request_id"]: r for r in client.get("/v1/me/requests", headers=PHONE).json()["requests"]}
    assert mine[urgent]["status"] == "scheduled" and mine[urgent]["appointment_id"] == apt["appointment_id"]
    assert mine[urgent]["note"] == "See you then."

    # Answered once only, and the queue moves on
    again = client.post(f"/v1/staff/patients/{patient_id}/requests/{urgent}/answer", json=answer, headers=NURSE)
    assert again.status_code == 409
    assert [r["request_id"] for r in client.get("/v1/staff/appointment-requests", headers=NURSE).json()["requests"]] == [plain]


def test_a_request_is_closed_with_a_note_and_a_call_back_is_called_back(client):
    patient_id = enrolled_patient(client)
    plain = ask(client, "r-1")
    call = ask(client, "r-2", "call_back")
    base = f"/v1/staff/patients/{patient_id}/requests"

    # Each kind answers its own way
    booking = {"status": "scheduled", "appointment": {"start": soon().isoformat()}}
    assert client.post(f"{base}/{call}/answer", json=booking, headers=DOCTOR).status_code == 422
    assert client.post(f"{base}/{plain}/answer", json={"status": "called_back"}, headers=DOCTOR).status_code == 422
    assert client.post(f"{base}/{plain}/answer", json={"status": "scheduled"}, headers=DOCTOR).status_code == 422

    closed = client.post(f"{base}/{plain}/answer", json={"status": "closed", "note": "Seen at the visit on Monday."},
                         headers=DOCTOR)
    assert closed.json()["status"] == "closed" and closed.json()["appointment"] is None
    assert client.post(f"{base}/{call}/answer", json={"status": "called_back"}, headers=DOCTOR).json()["status"] == "called_back"
    assert [r["status"] for r in client.get(base, headers=DOCTOR).json()["requests"]] == ["called_back", "closed"]


def test_a_follow_up_is_booked_without_a_request_moved_and_cancelled(client):
    patient_id = enrolled_patient(client)
    base = f"/v1/staff/patients/{patient_id}/appointments"

    video = {"start": soon(5).isoformat(), "type": "video"}
    assert client.post(base, json=video, headers=DOCTOR).status_code == 422          # a video needs its link
    past = {"start": (datetime.now(UTC) - timedelta(days=1)).isoformat()}
    assert client.post(base, json=past, headers=DOCTOR).status_code == 422          # not in the past
    made = client.post(base, json={"start": soon(5).isoformat(), "minutes": 45, "location": "Room 4"}, headers=DOCTOR)
    assert made.status_code == 201
    apt = made.json()
    assert apt["location"] == "Room 4" and apt["request_id"] is None

    # Moved to video, a day later
    later = soon(6, hour=16)
    moved = client.patch(f"{base}/{apt['appointment_id']}", headers=DOCTOR,
                         json={"start": later.isoformat(), "type": "video", "video_url": "https://meet.example.org/abc"})
    assert moved.status_code == 200
    assert moved.json()["type"] == "video" and moved.json()["location"] is None
    assert datetime.fromisoformat(moved.json()["start"]) == later
    assert datetime.fromisoformat(moved.json()["end"]) - later == timedelta(minutes=45)     # keeps its length
    assert client.patch(f"{base}/{apt['appointment_id']}", json={"video_url": ""}, headers=DOCTOR).status_code == 422

    # Cancelled: the app sees it so, and it can't be moved any more
    cancelled = client.post(f"{base}/{apt['appointment_id']}/cancel", headers=DOCTOR)
    assert cancelled.json()["status"] == "cancelled"
    assert client.get("/v1/me/care-plan", headers=PHONE).json()["appointments"][0]["status"] == "cancelled"
    assert client.patch(f"{base}/{apt['appointment_id']}", json={"minutes": 20}, headers=DOCTOR).status_code == 409


def test_the_schedule_lists_the_days_asked_for_without_cancelled_ones(client):
    patient_id = enrolled_patient(client)
    base = f"/v1/staff/patients/{patient_id}/appointments"
    near = client.post(base, json={"start": soon(1).isoformat()}, headers=DOCTOR).json()
    far = client.post(base, json={"start": soon(20).isoformat()}, headers=DOCTOR).json()
    gone = client.post(base, json={"start": soon(2).isoformat()}, headers=DOCTOR).json()
    client.post(f"{base}/{gone['appointment_id']}/cancel", headers=DOCTOR)

    two_weeks = client.get("/v1/staff/appointments", headers=NURSE).json()["appointments"]
    assert [a["appointment_id"] for a in two_weeks] == [near["appointment_id"]]
    month = client.get("/v1/staff/appointments", headers=NURSE, params={
        "start": datetime.now(UTC).isoformat(), "end": (datetime.now(UTC) + timedelta(days=30)).isoformat(),
        "include_cancelled": True}).json()["appointments"]
    assert [a["appointment_id"] for a in month] == [near["appointment_id"], gone["appointment_id"], far["appointment_id"]]
    assert [a["appointment_id"] for a in client.get(base, headers=NURSE).json()["appointments"]] == [
        near["appointment_id"], gone["appointment_id"], far["appointment_id"]]


def test_no_booking_once_monitoring_has_ended(client, db):
    patient_id = enrolled_patient(client)
    from app.models import Enrollment
    enrollment = db.query(Enrollment).filter(Enrollment.patient_id == patient_id).one()
    enrollment.status = "ended"
    db.commit()
    made = client.post(f"/v1/staff/patients/{patient_id}/appointments", json={"start": soon().isoformat()}, headers=DOCTOR)
    assert made.status_code == 409


def test_another_patients_request_or_appointment_is_not_found(client):
    patient_id = enrolled_patient(client)
    other = client.post("/v1/staff/patients", json={**NEW_PATIENT, "full_name": "Ana Silva"}, headers=DOCTOR).json()
    request_id = ask(client, "r-1")
    apt = client.post(f"/v1/staff/patients/{patient_id}/appointments", json={"start": soon().isoformat()}, headers=DOCTOR).json()
    other_base = f"/v1/staff/patients/{other['patient_id']}"
    assert client.post(f"{other_base}/requests/{request_id}/answer", json={"status": "closed"}, headers=DOCTOR).status_code == 404
    assert client.post(f"{other_base}/appointments/{apt['appointment_id']}/cancel", headers=DOCTOR).status_code == 404


def next_weekday(days_ahead=7):
    from zoneinfo import ZoneInfo
    day = (datetime.now(ZoneInfo("America/New_York")) + timedelta(days=days_ahead)).date()
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def at(day, hour, minute=0) -> str:
    from zoneinfo import ZoneInfo
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ZoneInfo("America/New_York")).isoformat()


def test_a_doctor_is_not_booked_twice_at_once(client):
    maria = enrolled_patient(client)
    ana = client.post("/v1/staff/patients", json={**NEW_PATIENT, "full_name": "Ana Silva"}, headers=DOCTOR).json()["patient_id"]
    day = next_weekday()
    first = client.post(f"/v1/staff/patients/{maria}/appointments", json={"start": at(day, 10)}, headers=DOCTOR).json()

    # Ana with the same doctor at 10:15: refused, naming the one in the way
    clash = client.post(f"/v1/staff/patients/{ana}/appointments", json={"start": at(day, 10, 15)}, headers=DOCTOR)
    assert clash.status_code == 409
    assert clash.json()["detail"] == "Dr Rivera already has an appointment from 10:00 to 10:30 with Maria Alvarez."
    # Another doctor at the same time, or the same doctor right after, is fine
    other = {"start": at(day, 10), "with_whom": "Dr Okafor"}
    assert client.post(f"/v1/staff/patients/{ana}/appointments", json=other, headers=DOCTOR).status_code == 201
    later = client.post(f"/v1/staff/patients/{ana}/appointments", json={"start": at(day, 10, 30), "with_whom": "dr rivera"},
                        headers=DOCTOR)
    assert later.status_code == 201

    # Moving into the 10:00 is refused too; moving the 10:00 itself within its own time is not
    moved = client.patch(f"/v1/staff/patients/{ana}/appointments/{later.json()['appointment_id']}",
                         json={"start": at(day, 10)}, headers=DOCTOR)
    assert moved.status_code == 409
    longer = client.patch(f"/v1/staff/patients/{maria}/appointments/{first['appointment_id']}",
                          json={"minutes": 20}, headers=DOCTOR)
    assert longer.status_code == 200

    # A cancelled appointment frees its time
    client.post(f"/v1/staff/patients/{maria}/appointments/{first['appointment_id']}/cancel", headers=DOCTOR)
    assert client.post(f"/v1/staff/patients/{ana}/appointments", json={"start": at(day, 10)}, headers=DOCTOR).status_code == 201


def test_availability_shows_the_days_free_and_taken_slots(client):
    maria = enrolled_patient(client)
    day = next_weekday()
    booked = client.post(f"/v1/staff/patients/{maria}/appointments", json={"start": at(day, 9, 30)}, headers=DOCTOR).json()

    got = client.get("/v1/staff/availability", params={"day": day.isoformat(), "with_whom": "Dr Rivera"}, headers=NURSE).json()
    assert got["open"] is True and got["opens"] == "09:00" and got["closes"] == "17:00"
    assert len(got["slots"]) == 16                                  # 9:00 to 17:00 in half hours
    taken = [s for s in got["slots"] if not s["free"]]
    assert [(s["patient_name"], s["appointment_id"]) for s in taken] == [("Maria Alvarez", booked["appointment_id"])]

    # Moving that appointment: its own slot counts as free
    moving = client.get("/v1/staff/availability", headers=NURSE, params={
        "day": day.isoformat(), "with_whom": "Dr Rivera", "ignore": booked["appointment_id"]}).json()
    assert all(s["free"] for s in moving["slots"])
    # An hour long: the slots that would run into 9:30 are taken, and the last starts at 16:00
    hour = client.get("/v1/staff/availability", headers=NURSE, params={
        "day": day.isoformat(), "with_whom": "Dr Rivera", "minutes": 60}).json()["slots"]
    assert [s["free"] for s in hour[:3]] == [False, False, True]
    assert len(hour) == 15

    saturday = day + timedelta(days=5 - day.weekday())
    closed = client.get("/v1/staff/availability", params={"day": saturday.isoformat()}, headers=NURSE).json()
    assert closed["open"] is False and closed["slots"] == []


def test_the_doctors_are_the_patients_doctors_and_who_is_booked(client):
    maria = enrolled_patient(client)
    client.post(f"/v1/staff/patients/{maria}/appointments", json={"start": at(next_weekday(), 11), "with_whom": "Dr Okafor"},
                headers=DOCTOR)
    assert client.get("/v1/staff/doctors", headers=NURSE).json()["doctors"] == ["Dr Okafor", "Dr Rivera"]


def test_the_phone_is_woken_when_the_care_team_changes_something(client, pushes):
    maria = enrolled_patient(client)
    # Without a push token, nothing is sent
    client.post(f"/v1/staff/patients/{maria}/messages", json={"body": "Hello"}, headers=DOCTOR)
    assert pushes == []

    assert client.post("/v1/me/push-token", json={"push_token": "fcm-token-1234567890"}, headers=PHONE).status_code == 204
    client.post(f"/v1/staff/patients/{maria}/messages", json={"body": "How are the mornings?"}, headers=DOCTOR)
    apt = client.post(f"/v1/staff/patients/{maria}/appointments", json={"start": at(next_weekday(), 11)}, headers=DOCTOR).json()
    client.post(f"/v1/staff/patients/{maria}/appointments/{apt['appointment_id']}/cancel", headers=DOCTOR)
    client.post(f"/v1/staff/patients/{maria}/check-in-requests", headers=DOCTOR)
    assert [(token, kind) for _, token, kind in pushes] == [
        ("fcm-token-1234567890", "new_message"), ("fcm-token-1234567890", "care_plan_changed"),
        ("fcm-token-1234567890", "care_plan_changed"), ("fcm-token-1234567890", "checkin_requested")]
