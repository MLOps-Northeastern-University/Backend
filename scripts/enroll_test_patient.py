"""Run the whole enrollment flow through the API, as the real apps would:

1. The nurse signs in and creates a Parkinson's patient (gets the one-time code).
2. The nurse sets the patient's prescription.
3. The patient signs up (or signs in) and enrolls with the code.

Then it prints both tokens, ready for Authorize in /docs.
The API must be running (uvicorn app.main:app --reload).

Usage:
    python -m scripts.enroll_test_patient

The test accounts are set below. Use test accounts only, never real ones.
"""
import json
import os
import sys
import urllib.error
import urllib.request

from app.config import settings

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
FIREBASE_URL = "https://identitytoolkit.googleapis.com/v1/accounts"

# Test accounts. The staff account needs the nurse or doctor role (scripts.set_staff_role).
STAFF_EMAIL = "nurse.test@mednova-hospital.org"
STAFF_PASSWORD = "123456"
PATIENT_EMAIL = "patient.test@example.com"
PATIENT_PASSWORD = "123456"

NEW_PATIENT = {
    "full_name": "Test Patient",
    "phone": "+1 555 0100",
    "age": 67,
    "sex": "male",
    "conditions": ["parkinsons"],
    "monitoring_days": 30,
}

PRESCRIPTION = {
    "medicines": [
        {"name": "Levodopa/Carbidopa", "dose": "100/25 mg", "times": ["08:00", "12:00", "16:00", "20:00"]},
        {"name": "Pramipexole", "dose": "0.25 mg", "times": ["08:00"]},
    ]
}


# ---------- Talking to Firebase and the API ----------

def send(method: str, url: str, body: dict, token: str | None = None) -> dict | list:
    """Send JSON and return the JSON reply. Raises HTTPError on a 4xx or 5xx."""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method=method)
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def error_text(error: urllib.error.HTTPError) -> str:
    """The message inside an error reply, from Firebase or from our API.
    An error reply can only be read once, so call this once per error."""
    reply = json.load(error)
    if "error" in reply:
        return reply["error"].get("message", "unknown error")
    return str(reply.get("detail", reply))


def firebase(action: str, email: str, password: str) -> str:
    """Sign in or sign up with Firebase and return the ID token."""
    url = f"{FIREBASE_URL}:{action}?key={settings.firebase_web_api_key}"
    body = {"email": email, "password": password, "returnSecureToken": True}
    return send("POST", url, body)["idToken"]


def api(method: str, path: str, body: dict, token: str, step: str) -> dict | list:
    """Call our API, or stop with a clear message if it fails."""
    try:
        return send(method, f"{API_URL}{path}", body, token)
    except urllib.error.HTTPError as error:
        sys.exit(f"{step} failed ({error.code}): {error_text(error)}")
    except urllib.error.URLError:
        sys.exit(f"Can't reach the API at {API_URL}. Is uvicorn running?")


# ---------- The three steps ----------

def sign_in_staff(email: str, password: str) -> str:
    try:
        return firebase("signInWithPassword", email, password)
    except urllib.error.HTTPError as error:
        sys.exit(f"Staff sign-in failed: {error_text(error)}")


def sign_up_or_in_patient(email: str, password: str) -> str:
    """Create the patient's account, or sign in if it already exists."""
    try:
        return firebase("signUp", email, password)
    except urllib.error.HTTPError as error:
        message = error_text(error)
        if message != "EMAIL_EXISTS":
            sys.exit(f"Patient sign-up failed: {message}")
    try:
        return firebase("signInWithPassword", email, password)
    except urllib.error.HTTPError as error:
        sys.exit(f"Patient sign-in failed: {error_text(error)}")


def create_patient(staff_token: str) -> dict:
    created = api("POST", "/v1/staff/patients", NEW_PATIENT, staff_token, "Creating the patient")
    print(f"Created patient {created['patient_id']} with code {created['one_time_code']}")
    return created


def set_prescription(staff_token: str, patient_id: str) -> list:
    path = f"/v1/staff/patients/{patient_id}/prescription"
    medicines = api("PUT", path, PRESCRIPTION, staff_token, "Setting the prescription")
    for medicine in medicines:
        print(
            f"Prescribed {medicine['name']} {medicine['dose']} at {', '.join(medicine['times'])}"
            f" (medicine_id {medicine['id']})"
        )
    return medicines


def enroll(patient_token: str, code: str) -> dict:
    enrolled = api("POST", "/v1/enroll", {"code": code}, patient_token, "Enrolling")
    print(f"Enrolled as {enrolled['patient_name']}")
    return enrolled


def main():
    if not settings.firebase_web_api_key:
        sys.exit("Set FIREBASE_WEB_API_KEY in .env first.")

    staff_token = sign_in_staff(STAFF_EMAIL, STAFF_PASSWORD)
    created = create_patient(staff_token)
    # set_prescription(staff_token, created["patient_id"])

    patient_token = sign_up_or_in_patient(PATIENT_EMAIL, PATIENT_PASSWORD)
    enroll(patient_token, created["one_time_code"])

    print("\nTokens for Authorize in /docs (valid for 1 hour):")
    print(f"\nStaff ({STAFF_EMAIL}):\n{staff_token}")
    print(f"\nPatient ({PATIENT_EMAIL}):\n{patient_token}")


if __name__ == "__main__":
    main()
