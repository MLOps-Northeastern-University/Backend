"""What the care team sends the patient app beyond messages: the care team's contacts,
appointments, lab results, and answers to the patient's requests. Until now only the laptop's /dev
page could send these; these are the signed-in versions, for the care portal.

    GET  /v1/staff/patients/{id}/care-team                     the contacts on the app's Care tab
    PUT  /v1/staff/patients/{id}/care-team
    GET  /v1/staff/patients/{id}/appointments
    POST /v1/staff/patients/{id}/appointments
    POST /v1/staff/patients/{id}/appointments/{apt_id}/cancel
    GET  /v1/staff/patients/{id}/labs
    POST /v1/staff/patients/{id}/labs                          with the report as a base64 PDF, if any
    GET  /v1/staff/patients/{id}/requests                      appointments and call backs asked for
    POST /v1/staff/patients/{id}/requests/{req_id}/answer      book it, mark it called back, or close it

Careportal has no screens for these yet (they aren't in its openapi/proposed.json). Each change
reaches the phone with a push and at its next sync, as from /dev.
"""
import base64
import binascii
from datetime import date, datetime, timedelta
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit import record
from app.auth import current_staff
from app.db import get_db
from app.models import Appointment, LabResult, Patient, PatientRequest, utc_now
from app.patient_data import add_message, appointment_view, lab_view, parse_public_id, public_id
from app.push import notify
from app.schemas import LabOut

router = APIRouter(prefix="/v1/staff", tags=["Care portal"])

ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Not a hospital account, or not a nurse or doctor"},
    404: {"description": "No patient, appointment or request with this ID"},
}
MAX_PDF_BYTES = 5 * 1024 * 1024
REQUEST_TITLES = {
    "scheduled": "Your appointment is booked",
    "called_back": "Your care team called you back",
    "closed": "Your request was closed",
}


# ---------- Shapes ----------


class CareContact(BaseModel):
    """One contact on the app's Care tab, in the shape the app reads."""

    doctor: str | None = Field(default=None, max_length=200)
    hospital: str | None = Field(default=None, max_length=200)
    clinic_phone: str | None = Field(default=None, max_length=30)
    hours: str | None = Field(default=None, max_length=100)


class CareTeam(BaseModel):
    contacts: list[CareContact] = Field(max_length=10)


class AppointmentOut(BaseModel):
    id: str
    start: datetime
    end: datetime
    type: Literal["in_person", "video"]
    with_whom: str | None
    location: str | None
    video_url: str | None
    status: Literal["confirmed", "cancelled"]


class NewAppointment(BaseModel):
    start: datetime
    minutes: int = Field(default=30, ge=5, le=240)
    type: Literal["in_person", "video"] = "in_person"
    with_whom: str | None = Field(default=None, max_length=200)
    location: str | None = Field(default=None, max_length=300)
    video_url: str | None = Field(default=None, max_length=500, pattern=r"^https://")


class NewLab(BaseModel):
    test_name: str = Field(min_length=1, max_length=200)
    value: float | None = None
    unit: str | None = Field(default=None, max_length=40)
    reference_range: str | None = Field(default=None, max_length=100)
    flag: Literal["low", "normal", "high"] = "normal"
    collected_on: date
    note: str | None = Field(default=None, max_length=1000)
    # The report, a PDF, base64. Up to 5 MB once decoded
    pdf_base64: str | None = None


class StaffRequestOut(BaseModel):
    id: str
    type: str
    reason: str
    preferred_times: list[str]
    status: str
    note: str | None
    appointment_id: str | None
    created_at: datetime
    updated_at: datetime | None


class RequestAnswer(BaseModel):
    status: Literal["scheduled", "called_back", "closed"]
    # Shown to the patient with the answer
    note: str | None = Field(default=None, max_length=500)
    # For "scheduled": the appointment it booked
    appointment: NewAppointment | None = None


# ---------- Helpers ----------


def find_patient(db: Session, patient_id: UUID) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")
    return patient


def appointment_out(appointment: Appointment) -> AppointmentOut:
    view = appointment_view(appointment)
    return AppointmentOut(
        id=view["id"], start=view["start"], end=view["end"], type=appointment.type,
        with_whom=appointment.with_whom, location=appointment.location,
        video_url=appointment.video_url, status=appointment.status,
    )


def add_appointment(db: Session, patient_id: UUID, body: NewAppointment) -> Appointment:
    is_video = body.type == "video"
    appointment = Appointment(
        patient_id=patient_id,
        start=body.start,
        end=body.start + timedelta(minutes=body.minutes),
        type=body.type,
        with_whom=body.with_whom,
        location=None if is_video else body.location,
        video_url=body.video_url if is_video else None,
        status="confirmed",
    )
    db.add(appointment)
    db.flush()
    return appointment


def request_out(row: PatientRequest) -> StaffRequestOut:
    return StaffRequestOut(
        id=public_id("req", row.id), type=row.type, reason=row.reason,
        preferred_times=row.preferred_times or [], status=row.status, note=row.note,
        appointment_id=public_id("apt", row.appointment_id) if row.appointment_id else None,
        created_at=row.created_at, updated_at=row.updated_at,
    )


# ---------- Care team ----------


@router.get("/patients/{patient_id}/care-team", response_model=CareTeam, responses=ERRORS)
def get_care_team(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """The contacts the app shows on its Care tab."""
    enrollment = find_patient(db, patient_id).enrollment
    return CareTeam(contacts=[CareContact(**c) for c in enrollment.care_team or []])


@router.put("/patients/{patient_id}/care-team", response_model=CareTeam, responses=ERRORS)
def set_care_team(patient_id: UUID, body: CareTeam, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Replace the contacts."""
    enrollment = find_patient(db, patient_id).enrollment
    enrollment.care_team = [c.model_dump() for c in body.contacts]
    record(db, staff, "care_plan.replaced", patient_id=patient_id, detail="care team")
    db.commit()
    notify(db, patient_id, "care_plan_changed")
    return body


# ---------- Appointments ----------


@router.get("/patients/{patient_id}/appointments", response_model=list[AppointmentOut], responses=ERRORS)
def list_appointments(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """The patient's appointments, soonest first, cancelled ones included."""
    find_patient(db, patient_id)
    rows = db.scalars(select(Appointment).where(Appointment.patient_id == patient_id).order_by(Appointment.start))
    return [appointment_out(row) for row in rows]


@router.post(
    "/patients/{patient_id}/appointments",
    status_code=status.HTTP_201_CREATED,
    response_model=AppointmentOut,
    responses=ERRORS,
)
def create_appointment(
    patient_id: UUID, body: NewAppointment, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Book an appointment. The app shows it on its Care tab."""
    find_patient(db, patient_id)
    appointment = add_appointment(db, patient_id, body)
    record(db, staff, "care_plan.replaced", patient_id=patient_id, detail="appointment added")
    db.commit()
    notify(db, patient_id, "care_plan_changed")
    return appointment_out(appointment)


@router.post("/patients/{patient_id}/appointments/{appointment_id}/cancel", response_model=AppointmentOut, responses=ERRORS)
def cancel_appointment(
    patient_id: UUID, appointment_id: str, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Cancel an appointment (apt_<n>). The app shows it as cancelled."""
    find_patient(db, patient_id)
    appointment = db.get(Appointment, parse_public_id("apt", appointment_id) or 0)
    if appointment is None or appointment.patient_id != patient_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such appointment for this patient.")
    if appointment.status != "cancelled":
        appointment.status = "cancelled"
        record(db, staff, "care_plan.replaced", patient_id=patient_id, detail="appointment cancelled")
        db.commit()
        notify(db, patient_id, "care_plan_changed")
    return appointment_out(appointment)


# ---------- Lab results ----------


@router.get("/patients/{patient_id}/labs", response_model=list[LabOut], responses=ERRORS)
def list_labs(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """The patient's lab results, newest first."""
    find_patient(db, patient_id)
    rows = db.scalars(
        select(LabResult).where(LabResult.patient_id == patient_id).order_by(LabResult.collected_on.desc(), LabResult.id.desc())
    )
    return [lab_view(row) for row in rows]


@router.post(
    "/patients/{patient_id}/labs",
    status_code=status.HTTP_201_CREATED,
    response_model=LabOut,
    responses={**ERRORS, 422: {"description": "Not valid, or the file isn't a PDF of up to 5 MB"}},
)
def add_lab(patient_id: UUID, body: NewLab, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Add a lab result. The app gets it, and its PDF, at once with a push."""
    find_patient(db, patient_id)
    file = None
    if body.pdf_base64:
        try:
            file = base64.b64decode(body.pdf_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "pdf_base64 isn't valid base64.") from None
        if not file.startswith(b"%PDF") or len(file) > MAX_PDF_BYTES:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The file must be a PDF of up to 5 MB.")
    lab = LabResult(
        patient_id=patient_id, test_name=body.test_name, value=body.value, unit=body.unit,
        reference_range=body.reference_range, flag=body.flag, collected_on=body.collected_on,
        note=body.note, file=file,
    )
    db.add(lab)
    record(db, staff, "patient.updated", patient_id=patient_id, detail="lab result added")
    db.commit()
    notify(db, patient_id, "lab_added")
    return lab_view(lab)


# ---------- The patient's requests ----------


@router.get("/patients/{patient_id}/requests", response_model=list[StaffRequestOut], responses=ERRORS)
def list_requests(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """What the patient asked for from the app, open ones first, then newest first."""
    find_patient(db, patient_id)
    rows = db.scalars(select(PatientRequest).where(PatientRequest.patient_id == patient_id)).all()
    rows = sorted(rows, key=lambda r: (r.status != "open", -r.created_at.timestamp()))
    return [request_out(row) for row in rows]


@router.post("/patients/{patient_id}/requests/{request_id}/answer", response_model=StaffRequestOut, responses=ERRORS)
def answer_request(
    patient_id: UUID,
    request_id: str,
    body: RequestAnswer,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Answer a request (req_<n>): book an appointment for it, say the patient was called back, or
    close it. The patient gets a message saying so."""
    find_patient(db, patient_id)
    row = db.get(PatientRequest, parse_public_id("req", request_id) or 0)
    if row is None or row.patient_id != patient_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such request for this patient.")
    if body.status == "scheduled" and body.appointment is None and row.appointment_id is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Booking a request needs its appointment.")

    row.status, row.note, row.updated_at = body.status, body.note, utc_now()
    if body.status == "scheduled" and body.appointment is not None:
        row.appointment_id = add_appointment(db, patient_id, body.appointment).id
    add_message(
        db, patient_id, "request_update", REQUEST_TITLES[body.status],
        body.note or ("See Care for the time and place." if body.status == "scheduled" else ""),
    )
    record(db, staff, "message.sent", patient_id=patient_id, detail=f"request answered: {body.status}")
    db.commit()
    notify(db, patient_id, "new_message")
    return request_out(row)
