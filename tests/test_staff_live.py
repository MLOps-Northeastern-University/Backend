"""The care portal's live view of the phone (app/routers/staff_live.py), driven
end to end with DEV_AUTH tokens: a staff member and a phone take turns, as
scripts/simulate_stream.py does."""
from datetime import UTC, datetime, timedelta

import pytest

from app.config import settings

STAFF = {"Authorization": "Bearer dev-staff:dr.rivera@mednova-hospital.org"}
NURSE = {"Authorization": "Bearer dev-staff:nurse.kim@mednova-hospital.org"}
PHONE = {"Authorization": "Bearer dev-phone-1"}
NEW_PATIENT = {
    "full_name": "Maria Alvarez",
    "phone": "+1 555 0100",
    "age": 68,
    "sex": "female",
    "conditions": ["parkinsons"],
    "monitoring_days": 30,
}


@pytest.fixture(autouse=True)
def dev_auth_on(monkeypatch):
    monkeypatch.setattr(settings, "dev_auth", True)


def enrolled_patient(client) -> str:
    created = client.post("/v1/staff/patients", json=NEW_PATIENT, headers=STAFF).json()
    assert client.post("/v1/enroll", json={"code": created["one_time_code"]}, headers=PHONE).status_code == 200
    return created["patient_id"]


def test_dev_staff_token_signs_in_with_a_role_from_the_email(client):
    assert client.get("/v1/staff/patients", headers=STAFF).status_code == 200
    assert client.get("/v1/staff/patients", headers=NURSE).status_code == 200
    admin = {"Authorization": "Bearer dev-staff:admin.lee@mednova-hospital.org"}
    assert client.get("/v1/staff/patients", headers=admin).status_code == 403
    gmail = {"Authorization": "Bearer dev-staff:someone@gmail.com"}
    assert client.get("/v1/staff/patients", headers=gmail).status_code == 403


def test_dev_staff_token_refused_when_dev_auth_is_off(client, monkeypatch):
    monkeypatch.setattr(settings, "dev_auth", False)
    from app import auth
    from app.firebase import NOT_SIGNED_IN

    def firebase_says_no(token):
        raise NOT_SIGNED_IN

    monkeypatch.setattr(auth, "verify_firebase_token", firebase_says_no)
    assert client.get("/v1/staff/patients", headers=STAFF).status_code == 401


def test_staff_message_reaches_the_phone_and_the_patients_request_reaches_the_inbox(client):
    patient_id = enrolled_patient(client)

    sent = client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": " How are the mornings? "}, headers=STAFF)
    assert sent.status_code == 201
    assert sent.json()["sender"] == "staff" and sent.json()["body"] == "How are the mornings?"

    on_phone = client.get("/v1/me/messages", headers=PHONE).json()["messages"]
    assert [m["body"] for m in on_phone] == ["How are the mornings?"]
    assert on_phone[0]["title"] == "Message from Dr Rivera"

    asked = client.post(
        "/v1/me/requests",
        json={"client_id": "req-1", "type": "call_back", "reason": "Stiff until 10 am"},
        headers=PHONE,
    )
    assert asked.status_code in (200, 201)

    inbox = client.get("/v1/staff/inbox", headers=STAFF).json()["conversations"]
    assert inbox[0]["patient_id"] == patient_id
    assert inbox[0]["unread_count"] == 1
    assert inbox[0]["last_message"]["sender"] == "patient"
    assert inbox[0]["last_message"]["body"] == "Call back request: Stiff until 10 am"

    thread = client.get(f"/v1/staff/patients/{patient_id}/messages", headers=STAFF).json()
    assert thread["can_message"] is True
    assert [m["sender"] for m in thread["messages"]] == ["staff", "patient"]

    assert client.post(f"/v1/staff/patients/{patient_id}/messages/read", headers=STAFF).json() == {"unread_count": 0}
    assert client.get("/v1/staff/inbox", headers=STAFF).json()["conversations"][0]["unread_count"] == 0


def test_care_plan_has_the_clinic_and_the_doctor_who_registered_the_patient(client, monkeypatch):
    monkeypatch.setattr(settings, "clinic_name", "MedNova Movement Disorders Clinic")
    monkeypatch.setattr(settings, "clinic_phone", "+1 617 555 0142")
    monkeypatch.setattr(settings, "clinic_hours", "Mon to Fri, 9 am to 5 pm")
    enrolled_patient(client)   # registered by Dr Rivera
    team = client.get("/v1/me/care-plan", headers=PHONE).json()["care_team"]
    assert team == [{"doctor": "Dr Rivera", "hospital": "MedNova Movement Disorders Clinic",
                     "clinic_phone": "+1 617 555 0142", "hours": "Mon to Fri, 9 am to 5 pm"}]


def test_a_nurse_who_registers_is_not_the_doctor_and_no_clinic_means_no_care_team(client):
    created = client.post("/v1/staff/patients", json=NEW_PATIENT, headers=NURSE).json()
    client.post("/v1/enroll", json={"code": created["one_time_code"]}, headers=PHONE)
    assert client.get("/v1/me/care-plan", headers=PHONE).json()["care_team"] == []


def test_patient_and_care_team_chat_both_ways(client):
    patient_id = enrolled_patient(client)
    client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "How are the mornings?"}, headers=STAFF)

    # The patient answers from the app; sending it again (a retry) saves it once
    reply = {"client_id": "m-1", "body": "  Stiff until my 8 am dose kicks in.  "}
    first = client.post("/v1/me/messages", json=reply, headers=PHONE)
    assert first.status_code == 201
    assert first.json()["sender"] == "patient" and first.json()["type"] == "patient"
    assert first.json()["body"] == "Stiff until my 8 am dose kicks in." and first.json()["client_id"] == "m-1"
    again = client.post("/v1/me/messages", json=reply, headers=PHONE)
    assert again.status_code == 200 and again.json()["id"] == first.json()["id"]

    # The phone sees the whole conversation, each side marked
    on_phone = client.get("/v1/me/messages", headers=PHONE).json()["messages"]
    assert [(m["sender"], m["body"]) for m in on_phone] == [
        ("care_team", "How are the mornings?"), ("patient", "Stiff until my 8 am dose kicks in.")]

    # The care team sees it as the patient's, unread until they open the thread
    thread = client.get(f"/v1/staff/patients/{patient_id}/messages", headers=STAFF).json()["messages"]
    assert [(m["sender"], m["sender_name"], m["kind"]) for m in thread][-1] == ("patient", "Maria Alvarez", "text")
    inbox = client.get("/v1/staff/inbox", headers=STAFF).json()["conversations"]
    assert inbox[0]["unread_count"] == 1 and inbox[0]["last_message"]["body"] == "Stiff until my 8 am dose kicks in."
    client.post(f"/v1/staff/patients/{patient_id}/messages/read", headers=STAFF)
    assert client.get("/v1/staff/inbox", headers=STAFF).json()["conversations"][0]["unread_count"] == 0


@pytest.mark.parametrize("body", [{"client_id": "m-1", "body": "   "}, {"client_id": "m-1", "body": "x" * 1001},
                                  {"client_id": "m-1", "body": "hi", "title": "extra"}, {"body": "no id"}])
def test_patient_message_must_be_a_real_message(client, body):
    enrolled_patient(client)
    assert client.post("/v1/me/messages", json=body, headers=PHONE).status_code == 422


def test_check_in_request_is_answered_by_the_next_check_in(client):
    patient_id = enrolled_patient(client)

    asked = client.post(f"/v1/staff/patients/{patient_id}/check-in-requests", headers=STAFF)
    assert asked.status_code == 201
    assert asked.json()["kind"] == "check_in_request" and asked.json()["answered_at"] is None
    # Only one waiting at a time
    assert client.post(f"/v1/staff/patients/{patient_id}/check-in-requests", headers=STAFF).status_code == 409

    phone_messages = client.get("/v1/me/messages", headers=PHONE).json()["messages"]
    assert phone_messages[-1]["type"] == "checkin_request"
    assert phone_messages[-1]["action"] == {"open": "checkin"}

    now = datetime.now(UTC)
    hour = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    client.post("/v1/me/responses", headers=PHONE, json={
        "client_id": "c1", "condition": "parkinsons", "answered_at": now.isoformat(),
        "period_start": hour.isoformat(), "trigger": "care_team_request",
        "answers": {"kinesia": "Good", "tremor": "None", "fall": "No"},
    })

    thread = client.get(f"/v1/staff/patients/{patient_id}/messages", headers=STAFF).json()
    assert thread["messages"][-1]["answered_at"] is not None


def test_cannot_message_a_patient_who_has_not_enrolled(client):
    patient_id = client.post("/v1/staff/patients", json=NEW_PATIENT, headers=STAFF).json()["patient_id"]
    assert client.get(f"/v1/staff/patients/{patient_id}/messages", headers=STAFF).json()["can_message"] is False
    assert client.post(f"/v1/staff/patients/{patient_id}/messages", json={"body": "hi"}, headers=STAFF).status_code == 409


def test_monitoring_shows_what_the_phone_sent(client):
    patient_id = enrolled_patient(client)
    client.put(
        f"/v1/staff/patients/{patient_id}/prescription",
        json={"medicines": [{"name": "Levodopa/Carbidopa", "dose": "25/100 mg", "times": ["00:00"]}]},
        headers=STAFF,
    )
    medicine_id = client.get("/v1/me/care-plan", headers=PHONE).json()["prescriptions"][0]["id"]

    empty = client.get(f"/v1/staff/patients/{patient_id}/monitoring/summary", headers=STAFF).json()
    assert empty["last_synced_at"] is None and empty["off_hours_per_day"] is None

    now = datetime.now(UTC)
    hour = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    client.post("/v1/me/predictions", headers=PHONE, json={"predictions": [
        {"client_id": "p1", "model_id": "parkinsons-risk-demo-v2", "pack_id": "parkinsons",
         "made_at": now.isoformat(), "hour_start": hour.isoformat(), "output": [0.9]},
    ]})
    client.post("/v1/me/doses", headers=PHONE, json={"doses": [
        # In the scored hour, so the day looked up below has it even just after midnight
        {"medicine_id": medicine_id, "client_id": "d1", "taken_at": (hour + timedelta(minutes=30)).isoformat()},
    ]})

    summary = client.get(f"/v1/staff/patients/{patient_id}/monitoring/summary", headers=STAFF).json()
    assert summary["last_synced_at"] is not None
    assert summary["timezone"] == "America/New_York"
    assert summary["first_day"] is not None

    from zoneinfo import ZoneInfo

    day = hour.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    timeline = client.get(f"/v1/staff/patients/{patient_id}/monitoring/days/{day}", headers=STAFF).json()
    assert timeline["interval_minutes"] == 60
    assert timeline["off_threshold"] == 2.0
    assert timeline["symptoms"][0]["tremor"] == pytest.approx(3.6)
    assert any(d["taken_at"] for d in timeline["doses"])

    trend = client.get(f"/v1/staff/patients/{patient_id}/monitoring/trend", headers=STAFF).json()
    assert trend["days"][-1]["day"] == day


def test_unknown_patient_is_404(client):
    missing = "00000000-0000-0000-0000-000000000000"
    for path in ("messages", "monitoring/summary", "monitoring/trend", "monitoring/days/2026-11-09", "monitoring/raw"):
        assert client.get(f"/v1/staff/patients/{missing}/{path}", headers=STAFF).status_code == 404


def test_care_portal_dev_server_may_call_the_api_from_a_browser(client):
    response = client.options("/v1/staff/inbox", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization",
    })
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = client.options("/v1/staff/inbox", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in other.headers


def test_the_day_marks_the_servers_score_of_the_hour_so_far(client, db):
    """The portal labels an hour "so far" while the engine's score of it is provisional."""
    from uuid import UUID
    from zoneinfo import ZoneInfo

    from app.models import Prediction

    patient_id = enrolled_patient(client)
    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    phone_hour = hour - timedelta(hours=1)
    client.post("/v1/me/predictions", headers=PHONE, json={"predictions": [
        {"client_id": "p1", "model_id": "parkinsons-risk-demo-v2", "pack_id": "parkinsons",
         "made_at": datetime.now(UTC).isoformat(), "hour_start": phone_hour.isoformat(), "output": [0.9]},
    ]})
    server = Prediction(patient_id=UUID(patient_id), client_id=f"server-m-v1-{hour:%Y%m%dT%H}", model_id="m-v1",
                        hour_start=hour, source="server", final=False, made_at=datetime.now(UTC),
                        output={"worn": True, "p_off": 0.5, "p_asleep": 0.0}, payload={})
    db.add(server)
    db.commit()

    def day_view():
        day = hour.astimezone(ZoneInfo("America/New_York")).date().isoformat()
        symptoms = client.get(f"/v1/staff/patients/{patient_id}/monitoring/days/{day}", headers=STAFF).json()["symptoms"]
        return {datetime.fromisoformat(s["start"].replace("Z", "+00:00")): s["provisional"] for s in symptoms}

    first = day_view()
    assert first[hour] is True
    if phone_hour in first:                                 # same local day, unless just after midnight
        assert first[phone_hour] is False                    # the phone's: never provisional
    server.final = True
    db.commit()
    assert day_view()[hour] is False


def test_the_day_has_every_window_the_engine_judged_for_zooming_in(client, db):
    """The timeline zooms from hours down to single 10-s windows: the day sends each window's P(OFF and
    awake) on the hours' scale, at its time from the day's start. Hours the phone scored have none."""
    from uuid import UUID
    from zoneinfo import ZoneInfo

    from app.models import Prediction
    from app.scoring.engine_scores import server_output

    patient_id = enrolled_patient(client)
    tz = ZoneInfo("America/New_York")
    day = (datetime.now(tz) - timedelta(days=1)).date()                     # a whole past day
    hour = datetime(day.year, day.month, day.day, 10, tzinfo=tz).astimezone(UTC)
    engine_hour = {"worn": True, "probs": {"state_now": [0.1] * 7}, "p_off": 0.5, "p_asleep": 0.0,
                   "windows": {"t": [0.0, 10.0, 3590.0], "p_off": [0.2, 0.9, 0.5], "p_asleep": [0.0, 0.5, 1.0]}}
    db.add(Prediction(patient_id=UUID(patient_id), client_id="server-m-v1-x", model_id="m-v1", hour_start=hour,
                      source="server", final=True, made_at=hour, output=server_output(engine_hour), payload={}))
    db.commit()

    got = client.get(f"/v1/staff/patients/{patient_id}/monitoring/days/{day.isoformat()}", headers=STAFF).json()
    windows = got["windows"]
    start = datetime(day.year, day.month, day.day, tzinfo=tz)
    assert datetime.fromisoformat(windows["start"].replace("Z", "+00:00")) == start
    assert windows["window_seconds"] == 10
    base = (hour - start).total_seconds()                                    # 10:00 local, 36000 s in
    assert windows["offsets"] == [base, base + 10, base + 3590]
    assert windows["tremor"] == [0.8, 1.8, 0.0]                              # 4 x P(OFF) x P(awake)

    other = enrolled_patient_two(client)
    empty = client.get(f"/v1/staff/patients/{other}/monitoring/days/{day.isoformat()}", headers=STAFF).json()
    assert empty["windows"] is None


def test_the_day_gives_each_output_on_its_own_scale(client, db):
    """Hours and windows carry P(OFF and awake), P(dyskinetic and awake), P(asleep) and the expected tremor
    (0 to 2) as the engine gives them, beside the older portals' tremor (the OFF risk times 4). An engine
    that doesn't give dyskinesia or tremor leaves them null."""
    from uuid import UUID
    from zoneinfo import ZoneInfo

    from app.models import Prediction
    from app.scoring.engine_scores import server_output

    patient_id = enrolled_patient(client)
    tz = ZoneInfo("America/New_York")
    day = (datetime.now(tz) - timedelta(days=1)).date()
    hour = datetime(day.year, day.month, day.day, 10, tzinfo=tz).astimezone(UTC)
    old_hour = hour + timedelta(hours=1)
    new = {"worn": True, "probs": {"state_now": [0.1] * 7}, "p_off": 0.5, "p_dyskinetic": 0.2, "p_asleep": 0.5,
           "p_any_tremor": 0.6, "tremor_score": 0.9,
           "windows": {"t": [0.0, 10.0], "p_off": [0.2, 0.8], "p_dyskinetic": [0.4, 0.0], "p_asleep": [0.0, 0.5],
                       "p_any_tremor": [0.1, 0.9], "tremor": [0.1, 1.5]}}
    old = {"worn": True, "probs": {"state_now": [0.1] * 7}, "p_off": 0.5, "p_asleep": 0.0,
           "windows": {"t": [0.0], "p_off": [0.5], "p_asleep": [0.0]}}
    for client_id, h, out in (("server-new", hour, new), ("server-old", old_hour, old)):
        db.add(Prediction(patient_id=UUID(patient_id), client_id=client_id, model_id="m-v1", hour_start=h,
                          source="server", final=True, made_at=h, output=server_output(out), payload={}))
    db.commit()

    got = client.get(f"/v1/staff/patients/{patient_id}/monitoring/days/{day.isoformat()}", headers=STAFF).json()
    assert got["off_cutoff"] == pytest.approx(0.5) and got["off_threshold"] == pytest.approx(2.0)
    first, second = got["symptoms"]
    assert first["p_off"] == pytest.approx(0.25)                 # P(OFF | awake) x P(awake)
    assert first["p_dyskinetic"] == pytest.approx(0.1) and first["dyskinesia"] == pytest.approx(0.1)
    assert first["p_asleep"] == pytest.approx(0.5) and first["tremor_score"] == pytest.approx(0.9)
    assert first["tremor"] == pytest.approx(1.0)                 # the older portals' OFF risk x 4, unchanged
    assert second["p_dyskinetic"] is None and second["tremor_score"] is None and second["dyskinesia"] == 0.0

    w = got["windows"]
    assert w["p_off"] == [0.2, 0.4, 0.5]                          # x P(awake): 0.8 x 0.5
    assert w["p_dyskinetic"] == [0.4, 0.0, None]
    assert w["p_asleep"] == [0.0, 0.5, 0.0]
    assert w["tremor_score"] == [0.1, 1.5, None]
    assert w["tremor"] == [0.8, 1.6, 2.0]                         # the older portals' scale


def test_a_check_in_on_the_day_carries_what_the_patient_answered(client):
    patient_id = enrolled_patient(client)
    client.post(f"/v1/staff/patients/{patient_id}/check-in-requests", headers=STAFF)
    now = datetime.now(UTC)
    hour = now.replace(minute=0, second=0, microsecond=0)
    client.post("/v1/me/responses", headers=PHONE, json={
        "client_id": "c1", "condition": "parkinsons", "answered_at": now.isoformat(),
        "period_start": hour.isoformat(), "trigger": "care_team_request",
        "answers": {"kinesia": "Slight akinesia (a little stiff or slow)", "tremor": "Severe", "fall": "No"},
    })
    later = now + timedelta(seconds=5)
    client.post("/v1/me/responses", headers=PHONE, json={
        "client_id": "c2", "condition": "parkinsons", "answered_at": later.isoformat(),
        "period_start": hour.isoformat(), "trigger": "prompt", "answers": {"kinesia": "Asleep"},
    })
    from zoneinfo import ZoneInfo

    day = now.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    check_ins = client.get(f"/v1/staff/patients/{patient_id}/monitoring/days/{day}", headers=STAFF).json()["check_ins"]
    answered = {c["answered_at"] is not None: c for c in check_ins}
    requested = [c for c in check_ins if c["kinesia"] == -1]
    assert requested and requested[0]["tremor"] == 2 and requested[0]["asleep"] is False
    asleep = [c for c in check_ins if c["asleep"]]
    assert asleep and asleep[0]["kinesia"] is None and asleep[0]["tremor"] is None
    assert answered[True]


def enrolled_patient_two(client) -> str:
    """A second patient, on its own phone."""
    created = client.post("/v1/staff/patients", json={**NEW_PATIENT, "full_name": "Second Patient"},
                          headers=STAFF).json()
    phone = {"Authorization": "Bearer dev-phone-2"}
    assert client.post("/v1/enroll", json={"code": created["one_time_code"]}, headers=phone).status_code == 200
    return created["patient_id"]


# ---------- Raw movement ----------


def upload_chunk(patient_id, start, rate, samples, wrist="left", fill=0):
    """Store a chunk ending at start + samples / rate, the way the phone's upload does, directly in the table."""
    import uuid

    from app.db import SessionLocal
    from app.models import WatchChunk
    from app.watch import encode_chunk

    start_ms = int(start.timestamp() * 1000)
    data = encode_chunk(start_ms, rate, 1000, [[fill, 0, 1000]] * samples)
    with SessionLocal() as db:
        db.add(WatchChunk(
            patient_id=uuid.UUID(patient_id), client_id=f"watch:{start_ms}:{rate}:{samples}",
            start=start, end=start + timedelta(seconds=samples / rate), start_ms=start_ms, rate_hz=rate,
            units="g", counts_per_g=1000, samples=samples, wrist=wrist, worn_minutes=1, format="cla1+gzip",
            sha256="0" * 64, data=data,
        ))
        db.commit()


def raw(client, patient_id, **params):
    return client.get(f"/v1/staff/patients/{patient_id}/monitoring/raw", params=params, headers=STAFF)


def test_raw_movement_is_empty_when_no_chunk_is_recent(client):
    patient_id = enrolled_patient(client)
    upload_chunk(patient_id, datetime.now(UTC) - timedelta(hours=2), 50, 100)

    body = raw(client, patient_id).json()

    assert body == {"wrist": None, "units": "g", "rate_hz": 25, "interval_ms": 40, "start_ms": 0, "x": [], "y": [], "z": [], "chunks": []}


def test_raw_movement_averages_to_25_hz_in_g_and_fills_gaps_with_null(client):
    patient_id = enrolled_patient(client)
    now = datetime.now(UTC).replace(microsecond=0)
    first = now - timedelta(minutes=10)
    # 50 Hz, 2 s: 50 points of 40 ms. The second starts 3 s after the first ends: 75 null slots between.
    upload_chunk(patient_id, first, 50, 100, wrist="left", fill=500)
    upload_chunk(patient_id, first + timedelta(seconds=5), 100, 200, wrist="right", fill=-250)

    response = raw(client, patient_id)
    body = response.json()

    assert response.status_code == 200
    assert body["wrist"] == "right"  # the newest chunk's
    assert body["units"] == "g" and body["rate_hz"] == 25 and body["interval_ms"] == 40
    assert body["start_ms"] == int(first.timestamp() * 1000)
    assert body["x"][:50] == [0.5] * 50
    assert body["x"][50:125] == [None] * 75
    assert body["x"][125:175] == [-0.25] * 50
    assert len(body["x"]) == len(body["y"]) == len(body["z"]) == 175
    assert body["z"][0] == 1.0 and body["y"][0] == 0.0
    assert [c["rate_hz"] for c in body["chunks"]] == [50, 100]  # newest last
    assert set(body["chunks"][0]) == {"client_id", "start", "end", "samples", "rate_hz", "worn_minutes", "received_at"}
    assert body["chunks"][0]["samples"] == 100


def test_raw_movement_only_takes_chunks_that_ended_in_the_window(client):
    patient_id = enrolled_patient(client)
    now = datetime.now(UTC)
    upload_chunk(patient_id, now - timedelta(minutes=20), 25, 25)
    upload_chunk(patient_id, now - timedelta(minutes=2), 25, 25)

    assert len(raw(client, patient_id).json()["chunks"]) == 2
    assert len(raw(client, patient_id, minutes=5).json()["chunks"]) == 1


def test_raw_movement_over_a_week_averages_longer_stretches(client):
    patient_id = enrolled_patient(client)
    now = datetime.now(UTC).replace(microsecond=0)
    upload_chunk(patient_id, now - timedelta(days=3), 25, 3000, fill=500)  # 2 minutes
    upload_chunk(patient_id, now - timedelta(days=8), 25, 25)  # older than a week

    body = raw(client, patient_id, minutes=7 * 24 * 60).json()

    # A week in at most an hour's worth of points (90,000): 6.72 s each
    assert body["interval_ms"] == 6720 and body["rate_hz"] == 1000 / 6720
    assert len(body["chunks"]) == 1
    assert 18 <= len(body["x"]) <= 19
    assert {v for v in body["x"] if v is not None} == {0.5}


@pytest.mark.parametrize("minutes", ["0", "10081", "-1", "abc"])
def test_raw_movement_minutes_must_be_1_to_a_week(client, minutes):
    patient_id = enrolled_patient(client)

    assert raw(client, patient_id, minutes=minutes).status_code == 422


def test_raw_movement_is_for_staff_only(client):
    patient_id = enrolled_patient(client)
    url = f"/v1/staff/patients/{patient_id}/monitoring/raw"

    assert client.get(url).status_code == 401
    assert client.get(url, headers=PHONE).status_code in (401, 403)
    assert client.get(url, headers=NURSE).status_code == 200


def test_the_day_marks_a_scheduled_dose_the_patient_skipped(client, db):
    from app.models import Prescription

    patient_id = enrolled_patient(client)
    client.put(
        f"/v1/staff/patients/{patient_id}/prescription",
        json={"medicines": [{"name": "Rasagiline", "dose": "1 mg", "times": ["08:00", "20:00"]}]},
        headers=STAFF,
    )
    medicine_id = client.get("/v1/me/care-plan", headers=PHONE).json()["prescriptions"][0]["id"]
    for row in db.query(Prescription).all():                 # prescribed a few days ago
        row.started_at = datetime.now(UTC) - timedelta(days=3)
    db.commit()
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("America/New_York")
    day = (datetime.now(tz) - timedelta(days=1)).date()
    due = datetime(day.year, day.month, day.day, 8, tzinfo=tz).astimezone(UTC)
    assert client.post("/v1/me/doses", headers=PHONE, json={"doses": [
        {"medicine_id": medicine_id, "client_id": "s1", "status": "skipped", "scheduled_for": due.isoformat()},
    ]}).status_code in (200, 201)

    doses = client.get(f"/v1/staff/patients/{patient_id}/monitoring/days/{day.isoformat()}", headers=STAFF).json()["doses"]
    by_time = {d["scheduled_for"]: d for d in doses}
    assert by_time["08:00"]["skipped"] is True and by_time["08:00"]["taken_at"] is None
    assert by_time["20:00"]["skipped"] is False


# ---------- Answered check-ins (the portal's notifications) ----------


def test_answered_check_ins_come_newest_first_in_words_with_the_patient(client):
    first = enrolled_patient(client)
    second = enrolled_patient_two(client)
    now = datetime.now(UTC)
    # The hour started at least 10 minutes ago, so both answers come after it at any minute.
    hour = (now - timedelta(minutes=10)).replace(minute=0, second=0, microsecond=0)
    client.post("/v1/me/responses", headers=PHONE, json={
        "client_id": "a1", "condition": "parkinsons", "answered_at": (now - timedelta(minutes=5)).isoformat(),
        "period_start": hour.isoformat(), "trigger": "care_team_request",
        "answers": {"kinesia": "Slight akinesia (a little stiff or slow)", "tremor": "Severe", "fall": "No"},
    })
    client.post("/v1/me/responses", headers={"Authorization": "Bearer dev-phone-2"}, json={
        "client_id": "b1", "condition": "parkinsons", "answered_at": now.isoformat(),
        "period_start": hour.isoformat(), "trigger": "prompt", "answers": {"kinesia": "Good", "tremor": "None"},
    })

    everyone = client.get("/v1/staff/check-ins", headers=STAFF)
    assert everyone.status_code == 200
    rows = everyone.json()
    assert [r["patient_id"] for r in rows] == [second, first]
    assert rows[1]["patient_name"] == "Maria Alvarez"
    assert rows[1]["kinesia"] == -1 and rows[1]["tremor"] == 2 and rows[1]["trigger"] == "care_team_request"
    assert rows[1]["answers"][0] == {
        "id": "kinesia",
        "question": "Think of the last full hour (for example 2 to 3 pm if it is now 3:20). How was your movement?",
        "answer": "Slight akinesia (a little stiff or slow)",
    }
    assert [a["answer"] for a in rows[1]["answers"]] == ["Slight akinesia (a little stiff or slow)", "Severe", "No"]
    assert rows[1]["model_p_off"] is None  # the hour isn't scored

    mine = client.get(f"/v1/staff/check-ins?patient_id={first}", headers=STAFF).json()
    assert [r["patient_id"] for r in mine] == [first]
    newer = client.get("/v1/staff/check-ins", params={"since": (now - timedelta(minutes=1)).isoformat()},
                       headers=STAFF).json()
    assert [r["patient_id"] for r in newer] == [second]
    assert client.get("/v1/staff/check-ins", headers=PHONE).status_code in (401, 403)


def test_monitoring_stopped_early_ends_when_it_was_stopped(client):
    patient_id = enrolled_patient(client)
    planned = client.get(f"/v1/staff/patients/{patient_id}", headers=STAFF).json()["monitoring_ends_at"]
    # The patient stops sharing in the app, on day 1 of 30.
    stopped = client.post("/v1/me/stop-sharing", json={"reason": "patient_choice"}, headers=PHONE)
    assert stopped.status_code == 204, stopped.text
    detail = client.get(f"/v1/staff/patients/{patient_id}", headers=STAFF).json()
    assert detail["status"] == "ended"
    ended = datetime.fromisoformat(detail["monitoring_ends_at"].replace("Z", "+00:00"))
    assert ended < datetime.fromisoformat(planned.replace("Z", "+00:00"))
    assert abs((datetime.now(UTC) - ended).total_seconds()) < 60


def test_monitoring_stopped_by_the_care_team_ends_then_too(client):
    patient_id = enrolled_patient(client)
    stopped = client.post(f"/v1/staff/patients/{patient_id}/end-monitoring", json={"reason": "Readmitted"},
                          headers=STAFF)
    assert stopped.status_code == 204, stopped.text
    ended = client.get(f"/v1/staff/patients/{patient_id}", headers=STAFF).json()["monitoring_ends_at"]
    assert abs((datetime.now(UTC) - datetime.fromisoformat(ended.replace("Z", "+00:00"))).total_seconds()) < 60
