"""Visits and clinician notes, as Careportal proposed them (openapi/proposed.json, PROPOSED.md item 8).

A visit runs like a consultation: anyone on the care team starts it (a nurse often takes the
intake), it is saved as it is filled in, and a doctor signs it, which locks the visit and its note
together. The motor exam, plan and referrals are a doctor's to enter. Signed visits and signed notes
are kept: never edited or deleted; a signed note takes addenda instead.

    GET    /v1/staff/patients/{id}/visits
    POST   /v1/staff/patients/{id}/visits                         start one (one in progress at a time)
    PATCH  /v1/staff/patients/{id}/visits/{visit_id}              save what was filled in
    POST   /v1/staff/patients/{id}/visits/{visit_id}/sign         doctors only; locks it
    DELETE /v1/staff/patients/{id}/visits/{visit_id}              discard one in progress
    GET    /v1/staff/visits/due?on=YYYY-MM-DD                     patients whose last visit booked that day
    GET    /v1/staff/patients/{id}/notes                          signed notes, and your own drafts
    POST   /v1/staff/patients/{id}/notes
    PATCH  /v1/staff/patients/{id}/notes/{note_id}                change your draft, or sign it
    DELETE /v1/staff/patients/{id}/notes/{note_id}                delete your draft
    POST   /v1/staff/patients/{id}/notes/{note_id}/addenda        add to a signed note

Scores are stored as totals, never the scales' item wording, which belongs to the International
Parkinson and Movement Disorder Society.
"""
from datetime import date, datetime
from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit import record
from app.auth import current_staff
from app.db import get_db
from app.models import ClinicianNote, NoteAddendum, Patient, as_utc, utc_now
from app.models import Visit as VisitRow
from app.routers.staff_live import PATIENT_TIMEZONE

router = APIRouter(prefix="/v1/staff", tags=["Visits and notes"])

ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Not a nurse or doctor, or not allowed for this role"},
    404: {"description": "No patient, visit or note with this ID"},
}
HOEHN_YAHR = {1, 1.5, 2, 2.5, 3, 4, 5}
# A number, listed as its allowed stages in the API contract, so the portal's types know them
HoehnYahr = Annotated[float, Field(json_schema_extra={"enum": [1, 1.5, 2, 2.5, 3, 4, 5]})]
# Only a doctor enters these: the motor exam, the plan and referrals
DOCTOR_ONLY = {"updrs_part3_total", "rest_tremor_score", "dyskinesia_during_exam", "hoehn_yahr", "plan", "referrals"}
Concern = Literal["not_asked", "no_concern", "concern"]
Referral = Literal["physiotherapy", "occupational_therapy", "speech_therapy"]


# ---------- Shapes (Careportal openapi/proposed.json) ----------


class BloodPressure(BaseModel):
    systolic: int = Field(ge=50, le=260)
    diastolic: int = Field(ge=30, le=160)


class Screening(BaseModel):
    """The yearly checks in the AAN 2020 Parkinson's quality measures."""

    mood: Concern
    psychosis: Concern
    impulse_control: Concern
    sleep: Concern
    cognition: Concern


# A new visit asks nothing yet
NOT_ASKED = {name: "not_asked" for name in ("mood", "psychosis", "impulse_control", "sleep", "cognition")}


class VisitFields(BaseModel):
    """Everything a visit records, each optional. Fields a visit always has (its time,
    setting, screening, plan, ...) can be left out but not sent as null: their type
    has no null, and None is only the "not sent" default."""

    visited_at: datetime = None
    setting: Literal["clinic", "video"] = None
    medication_state: Literal["on", "off"] | None = None
    last_dose_at: datetime | None = None
    updrs_part3_total: int | None = Field(default=None, ge=0, le=132)
    rest_tremor_score: int | None = Field(default=None, ge=0, le=4)
    dyskinesia_during_exam: Literal["none", "present", "interfered"] | None = None
    off_hours_per_day: float | None = Field(default=None, ge=0, le=24)
    dyskinesia_hours_per_day: float | None = Field(default=None, ge=0, le=24)
    hoehn_yahr: HoehnYahr | None = None
    falls_since_last_visit: int | None = Field(default=None, ge=0, le=99)
    freezing_of_gait: bool | None = None
    bp_lying: BloodPressure | None = None
    bp_standing: BloodPressure | None = None
    screening: Screening = None
    moca_score: int | None = Field(default=None, ge=0, le=30)
    exercise_advised: bool = None
    referrals: list[Referral] = None
    plan: str = Field(default=None, max_length=2000)
    next_visit_on: date | None = None
    note: str = Field(default=None, max_length=5000)

    @field_validator("hoehn_yahr")
    @classmethod
    def a_stage(cls, value):
        if value is not None and value not in HOEHN_YAHR:
            raise ValueError("must be one of 1, 1.5, 2, 2.5, 3, 4 or 5")
        return value

    @field_validator("referrals")
    @classmethod
    def no_repeats(cls, value):
        if value is not None and len(set(value)) != len(value):
            raise ValueError("each referral once")
        return value

    def check_hours(self):
        """OFF and dyskinesia hours a day, together, are at most 24."""
        if (self.off_hours_per_day or 0) + (self.dyskinesia_hours_per_day or 0) > 24:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "OFF and dyskinesia hours a day can't add up to more than 24."
            )


class VisitStart(BaseModel):
    visited_at: datetime
    setting: Literal["clinic", "video"]


class VisitChanges(VisitFields):
    """PATCH: only the fields sent change. visited_at and setting can change but not be cleared."""

    @field_validator("visited_at", "setting", "screening", "exercise_advised", "referrals", "plan", "note")
    @classmethod
    def not_null(cls, value):
        if value is None:
            raise ValueError("can't be empty")
        return value


class VisitInput(VisitFields):
    """Sign: the whole visit. Only visited_at, setting and medication_state need a value."""

    visited_at: datetime
    setting: Literal["clinic", "video"]
    medication_state: Literal["on", "off"]


class Visit(BaseModel):
    id: UUID
    visited_at: datetime
    setting: Literal["clinic", "video"]
    medication_state: Literal["on", "off"] | None
    last_dose_at: datetime | None
    updrs_part3_total: int | None
    rest_tremor_score: int | None
    dyskinesia_during_exam: Literal["none", "present", "interfered"] | None
    off_hours_per_day: float | None
    dyskinesia_hours_per_day: float | None
    hoehn_yahr: HoehnYahr | None
    falls_since_last_visit: int | None
    freezing_of_gait: bool | None
    bp_lying: BloodPressure | None
    bp_standing: BloodPressure | None
    screening: Screening
    moca_score: int | None
    exercise_advised: bool
    referrals: list[Referral]
    plan: str
    next_visit_on: date | None
    status: Literal["in_progress", "signed"]
    note: str
    started_at: datetime
    started_by_name: str
    signed_at: datetime | None
    signed_by_name: str | None


class VisitList(BaseModel):
    visits: list[Visit]


class DueVisit(BaseModel):
    patient_id: UUID
    full_name: str
    last_visit_on: date
    status: Literal["not_started", "in_progress", "seen"]


class DueVisitList(BaseModel):
    due: list[DueVisit]


class Addendum(BaseModel):
    id: UUID
    body: str
    author_name: str
    created_at: datetime


class Note(BaseModel):
    id: UUID
    kind: Literal["phone", "general"]
    body: str
    author_uid: str
    author_name: str
    author_role: Literal["nurse", "doctor"]
    created_at: datetime
    updated_at: datetime
    signed_at: datetime | None
    addenda: list[Addendum]


class NoteList(BaseModel):
    notes: list[Note]


class NoteInput(BaseModel):
    kind: Literal["phone", "general"]
    body: str = Field(min_length=1, max_length=5000)
    sign: bool


class NoteUpdate(BaseModel):
    body: str = Field(default=None, min_length=1, max_length=5000)
    sign: Literal[True] = None


class AddendumInput(BaseModel):
    body: str = Field(min_length=1, max_length=2000)


# ---------- Helpers ----------


def staff_name(staff: dict) -> str:
    return (staff.get("name") or staff.get("email") or "Care team")[:100]


def find_patient(db: Session, patient_id: UUID) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")
    return patient


def find_visit(db: Session, patient_id: UUID, visit_id: UUID, signed_message: str) -> VisitRow:
    """A visit in progress for this patient, or the refusal: 404, or 409 once signed."""
    find_patient(db, patient_id)
    visit = db.get(VisitRow, visit_id)
    if visit is None or visit.patient_id != patient_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such visit.")
    if visit.status == "signed":
        raise HTTPException(status.HTTP_409_CONFLICT, signed_message)
    return visit


def apply(visit: VisitRow, fields: dict) -> None:
    for name, value in fields.items():
        if name in ("bp_lying", "bp_standing", "screening") and value is not None:
            value = dict(value)
        setattr(visit, name, value)


def visit_view(visit: VisitRow) -> Visit:
    return Visit(
        id=visit.id,
        visited_at=as_utc(visit.visited_at),
        setting=visit.setting,
        medication_state=visit.medication_state,
        last_dose_at=as_utc(visit.last_dose_at),
        updrs_part3_total=visit.updrs_part3_total,
        rest_tremor_score=visit.rest_tremor_score,
        dyskinesia_during_exam=visit.dyskinesia_during_exam,
        off_hours_per_day=visit.off_hours_per_day,
        dyskinesia_hours_per_day=visit.dyskinesia_hours_per_day,
        hoehn_yahr=visit.hoehn_yahr,
        falls_since_last_visit=visit.falls_since_last_visit,
        freezing_of_gait=visit.freezing_of_gait,
        bp_lying=visit.bp_lying,
        bp_standing=visit.bp_standing,
        screening=Screening(**{**NOT_ASKED, **(visit.screening or {})}),
        moca_score=visit.moca_score,
        exercise_advised=visit.exercise_advised,
        referrals=visit.referrals or [],
        plan=visit.plan or "",
        next_visit_on=visit.next_visit_on,
        status=visit.status,
        note=visit.note or "",
        started_at=as_utc(visit.started_at),
        started_by_name=visit.started_by_name,
        signed_at=as_utc(visit.signed_at),
        signed_by_name=visit.signed_by_name,
    )


def local_day(moment: datetime) -> date:
    """The visit's day in the clinic's time zone, as the portal shows it."""
    return as_utc(moment).astimezone(ZoneInfo(PATIENT_TIMEZONE)).date()


def find_note(db: Session, patient_id: UUID, note_id: UUID) -> ClinicianNote:
    find_patient(db, patient_id)
    note = db.get(ClinicianNote, note_id)
    if note is None or note.patient_id != patient_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such note.")
    return note


def note_view(db: Session, note: ClinicianNote) -> Note:
    addenda = db.scalars(
        select(NoteAddendum).where(NoteAddendum.note_id == note.id).order_by(NoteAddendum.created_at)
    ).all()
    return Note(
        id=note.id, kind=note.kind, body=note.body, author_uid=note.author_uid, author_name=note.author_name,
        author_role=note.author_role, created_at=as_utc(note.created_at), updated_at=as_utc(note.updated_at),
        signed_at=as_utc(note.signed_at),
        addenda=[
            Addendum(id=a.id, body=a.body, author_name=a.author_name, created_at=as_utc(a.created_at))
            for a in addenda
        ],
    )


# ---------- Visits ----------


@router.get("/patients/{patient_id}/visits", response_model=VisitList, responses=ERRORS)
def list_visits(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Every visit, newest first: signed ones and any in progress."""
    find_patient(db, patient_id)
    visits = db.scalars(select(VisitRow).where(VisitRow.patient_id == patient_id).order_by(VisitRow.visited_at.desc())).all()
    return VisitList(visits=[visit_view(v) for v in visits])


@router.post(
    "/patients/{patient_id}/visits",
    status_code=status.HTTP_201_CREATED,
    response_model=Visit,
    responses={**ERRORS, 409: {"description": "A visit is already in progress"}},
)
def start_visit(patient_id: UUID, body: VisitStart, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Start a visit. Any clinician. One in progress at a time."""
    find_patient(db, patient_id)
    open_visit = db.scalar(select(VisitRow.id).where(VisitRow.patient_id == patient_id, VisitRow.status == "in_progress").limit(1))
    if open_visit is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "A visit is already in progress for this patient.")
    visit = VisitRow(
        patient_id=patient_id,
        visited_at=body.visited_at,
        setting=body.setting,
        screening=dict(NOT_ASKED),
        referrals=[],
        plan="",
        note="",
        exercise_advised=False,
        started_by=staff["uid"],
        started_by_name=staff_name(staff),
    )
    db.add(visit)
    record(db, staff, "visit.started", patient_id=patient_id)
    db.commit()
    return visit_view(visit)


@router.patch("/patients/{patient_id}/visits/{visit_id}", response_model=Visit, responses={**ERRORS, 409: {"description": "Signed"}})
def update_visit(
    patient_id: UUID, visit_id: UUID, body: VisitChanges, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Save the fields sent, as the visit is filled in. The motor exam, plan and referrals are doctors only."""
    changes = body.model_dump(exclude_unset=True)
    if staff.get("role") != "doctor" and DOCTOR_ONLY & changes.keys():
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only doctors can record clinical ratings.")
    visit = find_visit(db, patient_id, visit_id, "This visit is signed. Signed visits don't change.")
    apply(visit, changes)
    VisitFields(
        off_hours_per_day=visit.off_hours_per_day, dyskinesia_hours_per_day=visit.dyskinesia_hours_per_day
    ).check_hours()
    db.commit()
    return visit_view(visit)


@router.post("/patients/{patient_id}/visits/{visit_id}/sign", response_model=Visit, responses={**ERRORS, 409: {"description": "Already signed"}})
def sign_visit(
    patient_id: UUID, visit_id: UUID, body: VisitInput, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Save the whole visit, with its note, and lock it. Doctors only."""
    if staff.get("role") != "doctor":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only doctors can sign a visit.")
    body.check_hours()
    visit = find_visit(db, patient_id, visit_id, "This visit is already signed.")
    fields = body.model_dump()
    # Unsent lists and texts mean empty, not "keep"
    fields["screening"] = fields["screening"] or dict(NOT_ASKED)
    fields["referrals"] = fields["referrals"] or []
    fields["plan"] = fields["plan"] or ""
    fields["note"] = fields["note"] or ""
    fields["exercise_advised"] = bool(fields["exercise_advised"])
    apply(visit, fields)
    visit.status = "signed"
    visit.signed_at = utc_now()
    visit.signed_by = staff["uid"]
    visit.signed_by_name = staff_name(staff)
    record(db, staff, "visit.signed", patient_id=patient_id)
    db.commit()
    return visit_view(visit)


@router.delete(
    "/patients/{patient_id}/visits/{visit_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={**ERRORS, 409: {"description": "Signed visits are kept"}},
)
def discard_visit(patient_id: UUID, visit_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Discard a visit in progress, such as one started for the wrong patient."""
    visit = find_visit(db, patient_id, visit_id, "This visit is signed. Signed visits are kept.")
    db.delete(visit)
    record(db, staff, "visit.discarded", patient_id=patient_id)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/visits/due", response_model=DueVisitList, responses=ERRORS)
def due_visits(on: date = Query(), staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Patients due that day: each whose last signed visit before it booked its next visit for it,
    in name order, with whether that day's visit is not started, in progress or seen."""
    booked = db.scalars(select(VisitRow).where(VisitRow.next_visit_on == on, VisitRow.status == "signed")).all()
    due = []
    for patient_id in {v.patient_id for v in booked}:
        visits = db.scalars(
            select(VisitRow).where(VisitRow.patient_id == patient_id).order_by(VisitRow.visited_at.desc())
        ).all()
        booking = next((v for v in visits if v.status == "signed" and local_day(v.visited_at) < on), None)
        if booking is None or booking.next_visit_on != on:
            continue
        that_day = [v for v in visits if local_day(v.visited_at) == on]
        patient = db.get(Patient, patient_id)
        due.append(DueVisit(
            patient_id=patient_id,
            full_name=patient.full_name,
            last_visit_on=local_day(booking.visited_at),
            status="seen" if any(v.status == "signed" for v in that_day)
            else "in_progress" if that_day else "not_started",
        ))
    due.sort(key=lambda d: d.full_name.lower())
    return DueVisitList(due=due)


# ---------- Notes ----------


@router.get("/patients/{patient_id}/notes", response_model=NoteList, responses=ERRORS)
def list_notes(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Signed notes, plus your own drafts, newest first."""
    find_patient(db, patient_id)
    notes = db.scalars(
        select(ClinicianNote)
        .where(
            ClinicianNote.patient_id == patient_id,
            ClinicianNote.signed_at.is_not(None) | (ClinicianNote.author_uid == staff["uid"]),
        )
        .order_by(ClinicianNote.created_at.desc())
    ).all()
    return NoteList(notes=[note_view(db, n) for n in notes])


@router.post("/patients/{patient_id}/notes", status_code=status.HTTP_201_CREATED, response_model=Note, responses=ERRORS)
def create_note(patient_id: UUID, body: NoteInput, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Write a note, signed now or kept as your draft."""
    find_patient(db, patient_id)
    now = utc_now()
    note = ClinicianNote(
        patient_id=patient_id, kind=body.kind, body=body.body, author_uid=staff["uid"],
        author_name=staff_name(staff), author_role="doctor" if staff.get("role") == "doctor" else "nurse",
        created_at=now, updated_at=now, signed_at=now if body.sign else None,
    )
    db.add(note)
    if body.sign:
        record(db, staff, "note.signed", patient_id=patient_id)
    db.commit()
    return note_view(db, note)


def own_draft(db: Session, patient_id: UUID, note_id: UUID, staff: dict, signed_message: str) -> ClinicianNote:
    note = find_note(db, patient_id, note_id)
    if note.signed_at is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, signed_message)
    if note.author_uid != staff["uid"]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the author can change a draft.")
    return note


@router.patch("/patients/{patient_id}/notes/{note_id}", response_model=Note, responses={**ERRORS, 409: {"description": "Signed"}})
def update_note(
    patient_id: UUID, note_id: UUID, body: NoteUpdate, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Change your draft's text, or sign it."""
    note = own_draft(db, patient_id, note_id, staff, "This note is signed. Add an addendum instead.")
    now = utc_now()
    if body.body is not None:
        note.body = body.body
    note.updated_at = now
    if body.sign:
        note.signed_at = now
        record(db, staff, "note.signed", patient_id=patient_id)
    db.commit()
    return note_view(db, note)


@router.delete(
    "/patients/{patient_id}/notes/{note_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={**ERRORS, 409: {"description": "Signed notes are kept"}},
)
def delete_note(patient_id: UUID, note_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Delete your draft."""
    note = own_draft(db, patient_id, note_id, staff, "Signed notes are kept.")
    db.delete(note)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/patients/{patient_id}/notes/{note_id}/addenda",
    status_code=status.HTTP_201_CREATED,
    response_model=Note,
    responses={**ERRORS, 409: {"description": "A draft"}},
)
def add_addendum(
    patient_id: UUID, note_id: UUID, body: AddendumInput, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Add to a signed note."""
    note = find_note(db, patient_id, note_id)
    if note.signed_at is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Drafts are edited, not added to.")
    db.add(NoteAddendum(note_id=note.id, body=body.body, author_uid=staff["uid"], author_name=staff_name(staff)))
    record(db, staff, "note.addendum", patient_id=patient_id)
    db.commit()
    return note_view(db, note)
