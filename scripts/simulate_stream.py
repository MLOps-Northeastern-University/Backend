"""Pretend to be a phone and a care team member at once, against a running API,
to watch data go phone -> Backend -> care portal and back. Laptop only: needs
DEV_AUTH=true on the API (dev tokens, no Firebase). Standard library only.

    # 1. One-off: a patient, a phone enrolled to them, and a prescription
    python scripts/simulate_stream.py setup

    # 2. Stream as the phone: hourly check-ins, model scores, doses, steps and
    #    heart rate, 1-minute watch chunks, now and then a call-back request.
    #    It prints every message and prescription change the care team sends.
    python scripts/simulate_stream.py phone --interval 5

    # 3. In another terminal (or the care portal), act as the care team
    python scripts/simulate_stream.py staff-watch           # what the phone sent, live
    python scripts/simulate_stream.py say "How are the mornings?"
    python scripts/simulate_stream.py checkin               # ask for a check-in now
    python scripts/simulate_stream.py prescribe "Levodopa/Carbidopa" "25/100 mg" 07:00 11:00 15:00 19:00

    # Or all of it in one terminal: setup, then phone and care team taking turns
    python scripts/simulate_stream.py demo

To stream into a patient created in the care portal (Register patient), give
the phone its discharge code instead of running setup:

    python scripts/simulate_stream.py phone --code ABCD-EFGH

Who is who is kept in scripts/.simulate_stream.json (git-ignored): the patient
id and the phone's dev token, so later runs reuse them.
"""
import argparse
import base64
import gzip
import hashlib
import json
import math
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
from array import array
from datetime import UTC, datetime, timedelta
from pathlib import Path

STATE_FILE = Path(__file__).with_name(".simulate_stream.json")
DEFAULT_STAFF = "dr.rivera@mednova-hospital.org"
MODEL_ID = "parkinsons-risk-demo-v2"
KINESIA = [
    "Severe akinesia (could hardly move)", "Discomforting akinesia (stiff and slow)",
    "Slight akinesia (a little stiff or slow)", "Good", "Slight dyskinesia (a little extra movement)",
]
TREMOR = ["None", "Slight", "Severe"]
RATE_HZ, COUNTS_PER_G = 100, 4096


# ---------- Plumbing ----------


class Api:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, token: str, body=None, quiet=False):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method)
        request.add_header("Authorization", f"Bearer {token}")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
                return response.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:300]
            if not quiet:
                say("!", f"{method} {path} -> {error.code} {detail}")
            return error.code, None
        except (TimeoutError, ConnectionResetError) as error:
            # A slow or dropped answer skips this send; the stream goes on.
            if not quiet:
                say("!", f"{method} {path} -> no answer ({type(error).__name__}), skipped")
            return 0, None
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                if not quiet:
                    say("!", f"{method} {path} -> no answer (timeout), skipped")
                return 0, None
            sys.exit(f"Can't reach the API at {self.base} ({error.reason}). Is uvicorn running?")


def say(who: str, text: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')}  {who:<6} {text}", flush=True)


def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2))


def staff_token(email: str) -> str:
    return f"dev-staff:{email}"


def iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def hour_of(moment: datetime) -> datetime:
    return moment.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def need(state: dict, key: str) -> str:
    if key not in state:
        sys.exit("Run `simulate_stream.py setup` first (or `phone --code ...`).")
    return state[key]


# ---------- Setup ----------


def enroll_phone(api: Api, code: str) -> str:
    token = f"dev-sim-{uuid.uuid4()}"
    status, body = api.call("POST", "/v1/enroll", token, {"code": code})
    if status != 200:
        sys.exit("Enrolling failed: is the code right, and DEV_AUTH=true on the API?")
    say("phone", f"enrolled with code {code} as patient {body.get('patient_id')}")
    return token


def setup(api: Api, args) -> dict:
    staff = staff_token(args.staff)
    status, patient = api.call("POST", "/v1/staff/patients", staff, {
        "full_name": args.name, "phone": "+1 617 555 0142", "age": 68, "sex": "female",
        "conditions": ["parkinsons"], "monitoring_days": 30,
    })
    if status != 201:
        sys.exit("Creating the patient failed: is DEV_AUTH=true on the API?")
    say("staff", f"registered {args.name}: {patient['patient_id']}, code {patient['one_time_code']}")
    phone = enroll_phone(api, patient["one_time_code"])
    api.call("PUT", f"/v1/staff/patients/{patient['patient_id']}/prescription", staff, {"medicines": [
        {"name": "Levodopa/Carbidopa", "dose": "25/100 mg", "times": ["07:00", "11:00", "15:00", "19:00"]},
    ]})
    say("staff", "prescribed Levodopa/Carbidopa 25/100 mg at 07:00, 11:00, 15:00, 19:00")
    state = {"api": api.base, "patient_id": patient["patient_id"], "phone_token": phone, "staff": args.staff}
    save_state(state)
    say("", f"saved to {STATE_FILE.name}. Open the care portal on this patient to watch.")
    return state


# ---------- The phone ----------


def watch_chunk(start: datetime, seconds: int, symptoms: float) -> dict:
    """seconds of 100 Hz wrist movement as the watch packs it (CLA1 + gzip):
    gravity on z, everyday movement, and a 5 Hz tremor that grows with symptoms."""
    n = seconds * RATE_HZ
    xyz = array("h")
    phase = random.random() * math.tau
    for i in range(n):
        t = i / RATE_HZ
        tremor = 0.15 * symptoms * math.sin(math.tau * 5 * t + phase)
        sway = 0.08 * math.sin(math.tau * 0.3 * t) + random.gauss(0, 0.03)
        xyz.extend((
            int((sway + tremor) * COUNTS_PER_G),
            int((random.gauss(0, 0.03) + tremor * 0.6) * COUNTS_PER_G),
            int((1 + random.gauss(0, 0.02)) * COUNTS_PER_G),
        ))
    if sys.byteorder != "little":
        xyz.byteswap()
    start_ms = int(start.timestamp() * 1000)
    data = gzip.compress(struct.pack("<4sqhhi", b"CLA1", start_ms, RATE_HZ, COUNTS_PER_G, n) + xyz.tobytes())
    return {
        "client_id": f"watch:{start_ms}:{RATE_HZ}:{seconds * 1000}",
        "start": iso(start), "end": iso(start + timedelta(seconds=seconds)), "start_ms": start_ms,
        "rate_hz": RATE_HZ, "units": "g", "counts_per_g": COUNTS_PER_G, "samples": n,
        "wrist": "most_affected", "worn_minutes": max(1, seconds // 60), "format": "CLA1+gzip",
        "sha256": hashlib.sha256(data).hexdigest(), "data": base64.b64encode(data).decode(),
    }


class Phone:
    """One simulated phone. Each tick sends one or two things, the way the app's
    sync does, and checks what the care team sent."""

    def __init__(self, api: Api, token: str):
        self.api, self.token = api, token
        self.tick_count = 0
        self.off_risk = 0.35
        self.newest_message = None
        self.medicines: dict[str, dict] = {}
        self.chunk_clock = datetime.now(UTC) - timedelta(minutes=30)
        # Predictions start 12 hours back and move one hour per send, so the portal's day timeline fills in
        # while you watch; once caught up they keep updating the last full hour.
        self.prediction_hour = hour_of(datetime.now(UTC)) - timedelta(hours=12)
        self.check_messages(first=True)
        self.check_care_plan(first=True)

    def post(self, path: str, body) -> bool:
        status, _ = self.api.call("POST", path, self.token, body)
        return status in (200, 201)

    def symptoms(self) -> float:
        # A slow random walk, pulled up a little between doses
        self.off_risk = min(0.98, max(0.02, self.off_risk + random.gauss(0.02, 0.12)))
        return self.off_risk

    def send_prediction(self):
        risk = round(self.symptoms(), 3)
        hour = min(self.prediction_hour, hour_of(datetime.now(UTC)) - timedelta(hours=1))
        self.prediction_hour = hour + timedelta(hours=1)
        if self.post("/v1/me/predictions", {"predictions": [{
            "client_id": f"pred:{MODEL_ID}:{iso(hour)}:{self.tick_count}", "model_id": MODEL_ID,
            "pack_id": "parkinsons", "made_at": iso(datetime.now(UTC)), "hour_start": iso(hour),
            "output": [risk], "latency_ms": random.randint(3, 12),
        }]}):
            say("phone", f"model: OFF risk {risk:.2f} for {hour.astimezone().strftime('%H:00')}")

    def send_check_in(self, trigger="patient"):
        now = datetime.now(UTC)
        hour = hour_of(now) - timedelta(hours=1)
        kinesia = KINESIA[min(4, max(0, round((1 - self.off_risk) * 4)))]
        tremor = TREMOR[0 if self.off_risk < 0.4 else 1 if self.off_risk < 0.8 else 2]
        fall = "Yes" if random.random() < 0.03 else "No"
        if self.post("/v1/me/responses", {
            "client_id": f"checkin:{uuid.uuid4()}", "condition": "parkinsons", "answered_at": iso(now),
            "period_start": iso(hour), "trigger": trigger,
            "answers": {"kinesia": kinesia, "tremor": tremor, "freezing": "No", "fall": fall},
        }):
            say("phone", f"check-in ({trigger}): {kinesia.split(' (')[0]}, tremor {tremor}, fall {fall}")

    def send_dose(self):
        if not self.medicines:
            return
        medicine = random.choice(list(self.medicines.values()))
        taken = datetime.now(UTC)
        if self.post("/v1/me/doses", {"doses": [{
            "medicine_id": medicine["id"], "client_id": f"dose:{medicine['id']}:{iso(taken)}", "taken_at": iso(taken),
        }]}):
            self.off_risk = max(0.05, self.off_risk - 0.3)
            say("phone", f"dose taken: {medicine['name']} {medicine['dose']}")

    def send_readings(self):
        end = datetime.now(UTC)
        start = end - timedelta(minutes=5)
        steps, bpm = random.randint(80, 600), random.randint(62, 96)
        if self.post("/v1/me/readings", {"readings": [
            {"client_id": f"steps:{iso(start)}", "metric": "steps", "start": iso(start), "end": iso(end), "count": steps},
            {"client_id": f"hr:{iso(start)}", "metric": "heart_rate", "start": iso(start), "end": iso(end), "bpm": bpm},
        ]}):
            say("phone", f"Health Connect: {steps} steps, {bpm} bpm")

    def send_watch_chunk(self):
        start = self.chunk_clock
        if start > datetime.now(UTC) - timedelta(minutes=1):
            return
        if self.post("/v1/me/watch-chunks", watch_chunk(start, 60, self.off_risk)):
            say("watch", f"1 min of wrist movement from {start.astimezone().strftime('%H:%M')}")
        self.chunk_clock = start + timedelta(minutes=1)

    def send_request(self):
        reason = random.choice([
            "Stiff for an hour before my morning dose", "Feeling dizzy when I stand up",
            "Can we talk about the afternoon wearing off?",
        ])
        if self.post("/v1/me/requests", {"client_id": f"req:{uuid.uuid4()}", "type": "call_back", "reason": reason}):
            say("phone", f'asked for a call back: "{reason}"')

    def check_messages(self, first=False):
        path = "/v1/me/messages" + (f"?after={self.newest_message}" if self.newest_message else "")
        status, body = self.api.call("GET", path, self.token)
        if status != 200:
            return
        for message in body["messages"]:
            self.newest_message = message["id"]
            if first:
                continue
            say("phone", f"<< {message['type']}: {message['title']} - {message['body']}")
            if (message.get("action") or {}).get("open") == "checkin":
                self.send_check_in(trigger="care_team_request")

    def check_care_plan(self, first=False):
        status, plan = self.api.call("GET", "/v1/me/care-plan", self.token)
        if status != 200:
            return
        medicines = {m["id"]: m for m in plan.get("prescriptions", [])}
        if not first and medicines.keys() != self.medicines.keys():
            listed = ", ".join(f"{m['name']} {m['dose']} at {' '.join(m['times'])}" for m in medicines.values()) or "none"
            say("phone", f"<< prescription changed: {listed}")
        self.medicines = medicines

    def tick(self):
        self.tick_count += 1
        self.send_watch_chunk()
        step = self.tick_count % 6
        if step == 1:
            self.send_prediction()
        elif step == 2:
            self.send_readings()
        elif step == 3:
            self.send_check_in()
        elif step == 4 and random.random() < 0.6:
            self.send_dose()
        elif step == 5 and random.random() < 0.25:
            self.send_request()
        self.check_messages()
        self.check_care_plan()


# ---------- The care team ----------


class StaffWatcher:
    """Prints what the care portal would show as it changes."""

    def __init__(self, api: Api, token: str, patient_id: str):
        self.api, self.token, self.patient_id = api, token, patient_id
        self.seen_messages: set[str] = set()
        self.last_summary = None
        self.check(first=True)

    def check(self, first=False):
        status, thread = self.api.call("GET", f"/v1/staff/patients/{self.patient_id}/messages", self.token)
        if status == 200:
            for message in thread["messages"]:
                if message["id"] in self.seen_messages:
                    continue
                self.seen_messages.add(message["id"])
                if not first and message["sender"] == "patient":
                    say("portal", f'>> {message["sender_name"]}: {message["body"]}')
        status, summary = self.api.call("GET", f"/v1/staff/patients/{self.patient_id}/monitoring/summary", self.token)
        if status == 200:
            shown = {k: summary[k] for k in ("off_hours_per_day", "dose_adherence", "wear_time")}
            if shown != self.last_summary:
                self.last_summary = shown
                synced = (summary["last_synced_at"] or "never")[11:19]
                say("portal", "summary: " + ", ".join(f"{k}={v}" for k, v in shown.items()) + f", last sync {synced} UTC")


def staff_say(api: Api, state: dict, text: str):
    status, body = api.call("POST", f"/v1/staff/patients/{need(state, 'patient_id')}/messages",
                            staff_token(state.get("staff", DEFAULT_STAFF)), {"body": text})
    if status == 201:
        say("staff", f'>> sent "{body["body"]}"')


def staff_checkin(api: Api, state: dict):
    status, _ = api.call("POST", f"/v1/staff/patients/{need(state, 'patient_id')}/check-in-requests",
                         staff_token(state.get("staff", DEFAULT_STAFF)))
    if status == 201:
        say("staff", ">> asked for a check-in")


def staff_prescribe(api: Api, state: dict, name: str, dose: str, times: list[str]):
    status, _ = api.call("PUT", f"/v1/staff/patients/{need(state, 'patient_id')}/prescription",
                         staff_token(state.get("staff", DEFAULT_STAFF)),
                         {"medicines": [{"name": name, "dose": dose, "times": times}]})
    if status == 200:
        say("staff", f">> prescribed {name} {dose} at {' '.join(times)}")


# ---------- Commands ----------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default=None, help="The API's address (default http://localhost:8000)")
    parser.add_argument("--staff", default=DEFAULT_STAFF, help="Care team email for dev sign-in")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup", help="Register a patient, enroll a phone, prescribe")
    p.add_argument("--name", default="Maria Alvarez (simulated)")
    p = sub.add_parser("phone", help="Stream as the phone")
    p.add_argument("--interval", type=float, default=5, help="Seconds between sends")
    p.add_argument("--code", help="Enroll with this discharge code first (patient made in the portal)")
    p.add_argument("--count", type=int, default=0, help="Stop after this many sends (0: never)")
    p = sub.add_parser("staff-watch", help="Print what the phone sent, as the portal sees it")
    p.add_argument("--interval", type=float, default=3)
    p = sub.add_parser("say", help="Send the patient a message")
    p.add_argument("text")
    sub.add_parser("checkin", help="Ask the patient for a check-in")
    p = sub.add_parser("prescribe", help="Replace the prescription with one medicine")
    p.add_argument("name")
    p.add_argument("dose")
    p.add_argument("times", nargs="+")
    p = sub.add_parser("demo", help="setup, then the phone and the care team take turns")
    p.add_argument("--interval", type=float, default=3)
    p.add_argument("--name", default="Maria Alvarez (simulated)")
    p.add_argument("--count", type=int, default=40)
    args = parser.parse_args()

    state = load_state()
    api = Api(args.api or state.get("api") or "http://localhost:8000")

    if args.command == "setup":
        setup(api, args)
    elif args.command == "phone":
        if args.code:
            state = {**state, "api": api.base, "phone_token": enroll_phone(api, args.code)}
            state.pop("patient_id", None)
            save_state(state)
        phone = Phone(api, need(state, "phone_token"))
        say("phone", f"streaming every {args.interval:g} s to {api.base}. Ctrl+C stops.")
        sent = 0
        while args.count == 0 or sent < args.count:
            phone.tick()
            sent += 1
            time.sleep(args.interval)
    elif args.command == "staff-watch":
        watcher = StaffWatcher(api, staff_token(state.get("staff", args.staff)), need(state, "patient_id"))
        say("portal", "watching. Ctrl+C stops.")
        while True:
            time.sleep(args.interval)
            watcher.check()
    elif args.command == "say":
        staff_say(api, state, args.text)
    elif args.command == "checkin":
        staff_checkin(api, state)
    elif args.command == "prescribe":
        staff_prescribe(api, state, args.name, args.dose, args.times)
    elif args.command == "demo":
        state = setup(api, args)
        phone = Phone(api, state["phone_token"])
        watcher = StaffWatcher(api, staff_token(state["staff"]), state["patient_id"])
        script = {
            4: lambda: staff_say(api, state, "Hi Maria, we can see your watch data now. How are the mornings?"),
            10: lambda: staff_checkin(api, state),
            16: lambda: staff_prescribe(api, state, "Levodopa/Carbidopa", "25/100 mg", ["06:30", "10:30", "14:30", "18:30"]),
            22: lambda: staff_say(api, state, "Moved your doses 30 minutes earlier. Tell us how it goes."),
        }
        for step in range(1, args.count + 1):
            phone.tick()
            if step in script:
                script[step]()
            watcher.check()
            time.sleep(args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
