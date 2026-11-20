"""Appointments, as the care team manages them in the care portal's Appointments tab and on a patient's page.

The patient asks for an appointment in the app (POST /v1/me/requests); the care team books it here. The app
sees the booking in its care plan (appointments) and the request's new status in GET /v1/me/requests, and
reminds the patient the day before and two hours before. Call back requests are answered here too, but are
shown in Messages, not in the Appointments tab.

    GET  /v1/staff/appointment-requests                      everyone waiting for a booking, urgent first
    GET  /v1/staff/patients/{id}/requests                    one patient's requests, open first
    POST /v1/staff/patients/{id}/requests/{req}/answer       book it, say they were called back, or close it
    GET  /v1/staff/appointments?start=&end=                  the clinic's schedule
    GET  /v1/staff/patients/{id}/appointments                one patient's appointments
    POST /v1/staff/patients/{id}/appointments                book one without a request (a follow-up)
    PATCH /v1/staff/patients/{id}/appointments/{apt}         move it, or change how or where
    POST /v1/staff/patients/{id}/appointments/{apt}/cancel
"""
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator
from sqlalchemy import case, select
from sqlalchemy.orm import Session

from app.auth import current_staff
from app.db import get_db
from app.models import Appointment, Patient, PatientRequest, as_utc, utc_now
from app.patient_data import care_team_for, parse_public_id, public_id
from app.routers.staff_live import STAFF_ERRORS, get_patient, patient_name

router = APIRouter(prefix="/v1/staff", tags=["Care portal: appointments"])

BOOKABLE = ("appointment", "urgent_appointment")
# Booking a time this far in the past is a mistake (a wrong date), not a late entry
PAST_SLACK = timedelta(minutes=5)
SCHEDULE_DAYS = 14


# ---------- Shapes ----------


class StaffAppointment(BaseModel):
    appointment_id: str = Field(examples=["apt_32"])
    patient_id: UUID
    patient_name: str
    start: datetime
    end: datetime
    type: Literal["in_person", "video"]
    with_whom: str | None
    location: str | None
    video_url: str | None
    status: Literal["confirmed", "cancelled"]
    # The request it was booked for, if any
    request_id: str | None = Field(examples=["req_88"])


class StaffRequest(BaseModel):
    """A patient's request from the app, as the care team sees it."""

    request_id: str = Field(examples=["req_88"])
    patient_id: UUID
    patient_name: str
    type: Literal["appointment", "urgent_appointment", "call_back"]
    reason: str
    # As the patient chose them, in UTC
    preferred_times: list[datetime]
    status: Literal["open", "scheduled", "called_back", "closed"]
    # The care team's answer, which the patient sees
    note: str | None
    created_at: datetime
    updated_at: datetime | None
    appointment: StaffAppointment | None


class StaffRequestList(BaseModel):
    requests: list[StaffRequest]


class StaffAppointmentList(BaseModel):
    appointments: list[StaffAppointment]


def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    text = text.strip()
    return text or None


class AppointmentIn(BaseModel):
    """A booking. In person needs nothing more (the clinic is the place by default); video needs its link."""

    model_config = {"extra": "forbid"}

    start: AwareDatetime
    minutes: int = Field(default=30, ge=10, le=240)
    type: Literal["in_person", "video"] = "in_person"
    # Who the patient sees. Empty: the patient's doctor, else whoever books it.
    with_whom: str | None = Field(default=None, max_length=200)
    # In person only. Empty: the clinic's name.
    location: str | None = Field(default=None, max_length=300)
    # Video only
    video_url: str | None = Field(default=None, max_length=500)

    @field_validator("with_whom", "location", "video_url")
    @classmethod
    def trimmed(cls, value: str | None) -> str | None:
        return _clean(value)

    @model_validator(mode="after")
    def how_and_where(self):
        if self.type == "video":
            if not self.video_url or not self.video_url.startswith(("https://", "http://")):
                raise ValueError("A video appointment needs its link (https://...).")
            self.location = None
        else:
            self.video_url = None
        return self


class AppointmentChange(BaseModel):
    """Send only what changes. Changing to video needs a link; to in person, the link goes."""

    model_config = {"extra": "forbid"}

    start: AwareDatetime | None = None
    minutes: int | None = Field(default=None, ge=10, le=240)
    type: Literal["in_person", "video"] | None = None
    with_whom: str | None = Field(default=None, max_length=200)
    location: str | None = Field(default=None, max_length=300)
    video_url: str | None = Field(default=None, max_length=500)

    @field_validator("with_whom", "location", "video_url")
    @classmethod
    def trimmed(cls, value: str | None) -> str | None:
        return _clean(value)


class RequestAnswer(BaseModel):
    """scheduled books the appointment given; called_back and closed just answer. The note goes to the patient."""

    model_config = {"extra": "forbid"}

    status: Literal["scheduled", "called_back", "closed"]
    note: str | None = Field(default=None, max_length=500)
    appointment: AppointmentIn | None = None

    @field_validator("note")
    @classmethod
    def trimmed(cls, value: str | None) -> str | None:
        return _clean(value)

    @model_validator(mode="after")
    def booking_when_scheduled(self):
        if self.status == "scheduled" and self.appointment is None:
            raise ValueError("Booking it needs the appointment: its start, and how and where.")
        if self.status != "scheduled" and self.appointment is not None:
            raise ValueError("Only a scheduled answer books an appointment.")
        return self


# ---------- Views ----------


def appointment_out(db: Session, row: Appointment, patient: Patient | None = None) -> StaffAppointment:
    patient = patient or db.get(Patient, row.patient_id)
    request_id = db.scalar(select(PatientRequest.id).where(PatientRequest.appointment_id == row.id))
    return StaffAppointment(
        appointment_id=public_id("apt", row.id),
        patient_id=row.patient_id,
        patient_name=patient_name(patient),
        start=as_utc(row.start),
        end=as_utc(row.end),
        type=row.type,
        with_whom=row.with_whom,
        location=row.location,
        video_url=row.video_url,
        status=row.status,
        request_id=public_id("req", request_id) if request_id else None,
    )


def request_out(db: Session, row: PatientRequest, patient: Patient | None = None) -> StaffRequest:
    patient = patient or db.get(Patient, row.patient_id)
    appointment = db.get(Appointment, row.appointment_id) if row.appointment_id else None
    times = []
    for moment in row.preferred_times or []:
        try:
            times.append(as_utc(datetime.fromisoformat(moment)))
        except (TypeError, ValueError):
            continue
    return StaffRequest(
        request_id=public_id("req", row.id),
        patient_id=row.patient_id,
        patient_name=patient_name(patient),
        type=row.type,
        reason=row.reason,
        preferred_times=times,
        status=row.status,
        note=row.note,
        created_at=as_utc(row.created_at),
        updated_at=as_utc(row.updated_at),
        appointment=appointment_out(db, appointment, patient) if appointment else None,
    )


def urgent_then_oldest(query):
    return query.order_by(case((PatientRequest.type == "urgent_appointment", 0), else_=1), PatientRequest.created_at)


# ---------- Booking ----------


def can_book(patient: Patient) -> None:
    """Only while the patient's app can still show it: before they enroll (it shows once they do) or while monitoring."""
    enrollment = patient.enrollment
    if enrollment is None or enrollment.status not in ("pending", "active"):
        raise HTTPException(status.HTTP_409_CONFLICT, "Monitoring has ended for this patient.")


def not_in_the_past(start: datetime) -> None:
    if as_utc(start) < datetime.now(UTC) - PAST_SLACK:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "That time has passed. Choose a time ahead.")


def book(db: Session, patient: Patient, booking: AppointmentIn, staff: dict) -> Appointment:
    can_book(patient)
    not_in_the_past(booking.start)
    team = (care_team_for(patient.enrollment) or [{}])[0] if patient.enrollment else {}
    row = Appointment(
        patient_id=patient.id,
        start=as_utc(booking.start),
        end=as_utc(booking.start) + timedelta(minutes=booking.minutes),
        type=booking.type,
        with_whom=booking.with_whom or team.get("doctor") or staff.get("name"),
        location=None if booking.type == "video" else booking.location or team.get("hospital"),
        video_url=booking.video_url if booking.type == "video" else None,
        status="confirmed",
    )
    db.add(row)
    db.flush()
    return row


def own_appointment(db: Session, patient: Patient, appointment_id: str) -> Appointment:
    row = db.get(Appointment, parse_public_id("apt", appointment_id) or 0)
    if row is None or row.patient_id != patient.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such appointment for this patient.")
    return row


# ---------- Requests ----------


@router.get("/appointment-requests", response_model=StaffRequestList, responses=STAFF_ERRORS)
def waiting_requests(
    status_filter: Literal["open", "scheduled", "closed", "all"] = Query(default="open", alias="status"),
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Every patient's appointment requests (not call backs), urgent first, then oldest: the Appointments tab's
    queue. status=open (the default) is the ones waiting for a booking."""
    query = select(PatientRequest).where(PatientRequest.type.in_(BOOKABLE))
    if status_filter != "all":
        query = query.where(PatientRequest.status == status_filter)
    return StaffRequestList(requests=[request_out(db, r) for r in db.scalars(urgent_then_oldest(query))])


@router.get("/patients/{patient_id}/requests", response_model=StaffRequestList, responses=STAFF_ERRORS)
def patient_requests(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """One patient's requests from the app (appointments and call backs), open first, then newest."""
    patient = get_patient(db, patient_id)
    rows = db.scalars(
        select(PatientRequest)
        .where(PatientRequest.patient_id == patient.id)
        .order_by(case((PatientRequest.status == "open", 0), else_=1), PatientRequest.created_at.desc())
    )
    return StaffRequestList(requests=[request_out(db, r, patient) for r in rows])


@router.post(
    "/patients/{patient_id}/requests/{request_id}/answer",
    response_model=StaffRequest,
    responses={**STAFF_ERRORS, 409: {"description": "Answered already, or monitoring has ended"}},
)
def answer_request(
    patient_id: UUID,
    request_id: str,
    body: RequestAnswer,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Answer a patient's request: book the appointment (scheduled), say they were called back, or close it
    with a note. The patient sees the new status and the note in the app; a booking shows on their Care tab."""
    patient = get_patient(db, patient_id)
    row = db.get(PatientRequest, parse_public_id("req", request_id) or 0)
    if row is None or row.patient_id != patient.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such request for this patient.")
    if row.status != "open":
        raise HTTPException(status.HTTP_409_CONFLICT, "This request has been answered already.")
    if body.status == "scheduled" and row.type not in BOOKABLE:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "A call back request isn't booked as an appointment.")
    if body.status == "called_back" and row.type != "call_back":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Only a call back request is answered with a call back.")
    if body.status == "scheduled":
        row.appointment_id = book(db, patient, body.appointment, staff).id
    row.status = body.status
    row.note = body.note
    row.updated_at = utc_now()
    db.commit()
    return request_out(db, row, patient)


# ---------- Appointments ----------


@router.get("/appointments", response_model=StaffAppointmentList, responses=STAFF_ERRORS)
def schedule(
    start: AwareDatetime | None = Query(default=None, description="From (default: the start of today, UTC)"),
    end: AwareDatetime | None = Query(default=None, description="Until (default: two weeks after start)"),
    include_cancelled: bool = False,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """The clinic's appointments that start between start and end, soonest first."""
    since = as_utc(start) if start else datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    until = as_utc(end) if end else since + timedelta(days=SCHEDULE_DAYS)
    if until <= since:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "end must be after start.")
    query = select(Appointment).where(Appointment.start >= since, Appointment.start < until)
    if not include_cancelled:
        query = query.where(Appointment.status == "confirmed")
    rows = db.scalars(query.order_by(Appointment.start))
    return StaffAppointmentList(appointments=[appointment_out(db, r) for r in rows])


@router.get("/patients/{patient_id}/appointments", response_model=StaffAppointmentList, responses=STAFF_ERRORS)
def patient_appointments(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """One patient's appointments, cancelled ones too, soonest first."""
    patient = get_patient(db, patient_id)
    rows = db.scalars(select(Appointment).where(Appointment.patient_id == patient.id).order_by(Appointment.start))
    return StaffAppointmentList(appointments=[appointment_out(db, r, patient) for r in rows])


@router.post(
    "/patients/{patient_id}/appointments",
    status_code=status.HTTP_201_CREATED,
    response_model=StaffAppointment,
    responses={**STAFF_ERRORS, 409: {"description": "Monitoring has ended"}},
)
def new_appointment(
    patient_id: UUID, body: AppointmentIn, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Book an appointment the patient didn't ask for, such as a follow-up. It shows on their Care tab."""
    patient = get_patient(db, patient_id)
    row = book(db, patient, body, staff)
    db.commit()
    return appointment_out(db, row, patient)


@router.patch(
    "/patients/{patient_id}/appointments/{appointment_id}",
    response_model=StaffAppointment,
    responses={**STAFF_ERRORS, 409: {"description": "Cancelled, or monitoring has ended"}},
)
def change_appointment(
    patient_id: UUID,
    appointment_id: str,
    body: AppointmentChange,
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """Move an appointment, or change how or where it is. The app shows the new time and reminds again."""
    patient = get_patient(db, patient_id)
    row = own_appointment(db, patient, appointment_id)
    if row.status == "cancelled":
        raise HTTPException(status.HTTP_409_CONFLICT, "This appointment was cancelled. Book a new one instead.")
    can_book(patient)
    changes = body.model_dump(exclude_unset=True)
    minutes = changes.get("minutes") or int((as_utc(row.end) - as_utc(row.start)).total_seconds() // 60)
    if "start" in changes:
        if changes["start"] is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "start can't be empty.")
        not_in_the_past(changes["start"])
        row.start = as_utc(changes["start"])
    row.end = as_utc(row.start) + timedelta(minutes=minutes)
    kind = changes.get("type") or row.type
    if "with_whom" in changes and changes["with_whom"]:
        row.with_whom = changes["with_whom"]
    if kind == "video":
        url = changes.get("video_url") if "video_url" in changes else row.video_url
        if not url or not url.startswith(("https://", "http://")):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "A video appointment needs its link (https://...).")
        row.type, row.video_url, row.location = "video", url, None
    else:
        place = changes.get("location") if "location" in changes else row.location
        team = (care_team_for(patient.enrollment) or [{}])[0] if patient.enrollment else {}
        row.type, row.video_url, row.location = "in_person", None, place or team.get("hospital")
    db.commit()
    return appointment_out(db, row, patient)


@router.post(
    "/patients/{patient_id}/appointments/{appointment_id}/cancel",
    response_model=StaffAppointment,
    responses=STAFF_ERRORS,
)
def cancel_appointment(
    patient_id: UUID, appointment_id: str, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Cancel it. The app shows it as cancelled and stops its reminders. Cancelling twice is fine."""
    patient = get_patient(db, patient_id)
    row = own_appointment(db, patient, appointment_id)
    row.status = "cancelled"
    db.commit()
    return appointment_out(db, row, patient)
