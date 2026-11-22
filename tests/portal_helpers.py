"""Sign-ins and a patient with a phone, shared by the care portal tests. Use with the dev_auth fixture."""

DOCTOR = {"Authorization": "Bearer dev-staff:dr.rivera@mednova-hospital.org"}
NURSE = {"Authorization": "Bearer dev-staff:nurse.kim@mednova-hospital.org"}
ADMIN = {"Authorization": "Bearer dev-staff:admin.lee@mednova-hospital.org"}
OTHER_ADMIN = {"Authorization": "Bearer dev-staff:admin.ortiz@mednova-hospital.org"}
PHONE = {"Authorization": "Bearer dev-phone-1"}

PATIENT = {
    "full_name": "Maria Alvarez",
    "phone": "+1 555 0100",
    "age": 68,
    "sex": "female",
    "conditions": ["parkinsons"],
    "monitoring_days": 30,
}


def new_patient(client, **changes) -> str:
    """A registered patient who hasn't enrolled yet."""
    response = client.post("/v1/staff/patients", json={**PATIENT, **changes}, headers=DOCTOR)
    assert response.status_code == 201, response.text
    return response.json()["patient_id"]


def phone(name: str) -> dict:
    """Another phone's sign-in: each phone account can enroll only one patient."""
    return {"Authorization": f"Bearer dev-{name}"}


def enrolled_patient(client, push_token: str | None = "push-token-1", headers: dict = PHONE, **changes) -> str:
    """A patient whose phone (PHONE unless given) has enrolled, and sent its push token."""
    created = client.post("/v1/staff/patients", json={**PATIENT, **changes}, headers=DOCTOR).json()
    assert client.post("/v1/enroll", json={"code": created["one_time_code"]}, headers=headers).status_code == 200
    if push_token:
        assert client.post("/v1/me/push-token", json={"push_token": push_token}, headers=headers).status_code == 204
    return created["patient_id"]
