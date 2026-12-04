"""What the care portal shows of the phone's data, and what it sends back.

The paths and shapes are the ones Careportal proposed (Careportal
openapi/proposed.json), so its Messages, Inbox and Monitoring screens work
against this API without changes:

    GET  /v1/staff/inbox
    GET  /v1/staff/patients/{id}/messages             the conversation
    POST /v1/staff/patients/{id}/messages             care team -> phone (GET /v1/me/messages)
    POST /v1/staff/patients/{id}/messages/read
    POST /v1/staff/patients/{id}/check-in-requests    phone asks the patient for a check-in
    GET  /v1/staff/patients/{id}/monitoring/summary
    GET  /v1/staff/patients/{id}/monitoring/days/{day}
    GET  /v1/staff/patients/{id}/monitoring/trend
    GET  /v1/staff/patients/{id}/monitoring/raw       the newest raw wrist samples: 25 points a second up to an hour, averaged stretches up to a week

What the patient says in the conversation is their messages from the app
(POST /v1/me/messages) and their call back requests. Appointment requests are
the Appointments tab's (app/routers/staff_appointments.py), not the thread's.

Each hour and each worn 10-s window comes with what the model says, each on its own scale:
p_off and p_dyskinetic (the chance of the waking state, times the chance of being awake),
p_asleep, and tremor_score (the expected diary tremor: 0 none, 1 slight, 2 severe). The OFF line
is off_cutoff on p_off. A value the model doesn't give (a phone model, an older engine) is null.

Older portals read tremor (and tremor_low, tremor_high) and off_threshold: the OFF risk times 4
on the 0 to 4 scale. They stay, unchanged, until every portal reads the fields above.
Numbers with no source yet (dyskinesia hours) are null.
"""
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo

import math

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.audit import record
from app.auth import current_staff
from app.db import get_db
from app.model_metrics import OFF_CUTOFF, answer_score, newest_per_hour, number, off_risk
from app.packs import load_pack
from app.push import notify
from app.watch import BadChunk, read_chunk
from app.models import (
    DoseEvent as DoseRow,
    Message as MessageRow,
    Patient,
    PatientRequest,
    Prediction,
    Prescription,
    QuestionnaireResponse,
    Reading,
    StaffThreadRead,
    WatchChunk,
    WristHour,
    as_utc,
    utc_now,
)

router = APIRouter(prefix="/v1/staff", tags=["Care portal"])

STAFF_ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Not a hospital account, or not a nurse or doctor"},
    404: {"description": "No patient with this ID"},
}

# Patients don't have a time zone yet; days and dose times are in this one.
PATIENT_TIMEZONE = "America/New_York"
SUMMARY_DAYS = 14
BASELINE_DAYS = 7
# Dose response: from an hour before a dose to five hours after, in the model's own steps (an hour)
DOSE_RESPONSE_MINUTES = list(range(-60, 301, 60))
# The patient's main Parkinson's medicine is the one whose name has one of these, else the one
# taken most often
MAIN_MEDICINE_NAMES = ("levodopa", "carbidopa", "sinemet", "rytary", "madopar", "stalevo")
# Waking hours, from and before, for OFF hours and wear time
WAKING = (6, 23)
# The model judges the watch in 10-s windows (the timeline zoomed in all the way)
WINDOW_SECONDS = 10
# A dose logged this close to its scheduled time counts as that dose
DOSE_WINDOW = timedelta(minutes=60)
STAFF_TITLE = "Message from "
REQUEST_LABELS = {
    "appointment": "Appointment request",
    "urgent_appointment": "Urgent appointment request",
    "call_back": "Call back request",
}


# ---------- Shapes (Careportal openapi/proposed.json) ----------


class Message(BaseModel):
    id: str
    sender: Literal["patient", "staff"]
    sender_name: str
    kind: Literal["text", "check_in_request"]
    body: str | None
    sent_at: datetime
    answered_at: datetime | None


class MessageThread(BaseModel):
    patient_id: UUID
    can_message: bool
    messages: list[Message]


class NewMessage(BaseModel):
    body: str = Field(min_length=1, max_length=1000)

    @field_validator("body")
    @classmethod
    def not_blank(cls, body: str) -> str:
        if not body.strip():
            raise ValueError("body can't be blank")
        return body.strip()


class ConversationSummary(BaseModel):
    patient_id: UUID
    patient_name: str
    unread_count: int
    last_message: Message


class Inbox(BaseModel):
    conversations: list[ConversationSummary]


class MessagesRead(BaseModel):
    unread_count: Literal[0]


class MonitoringSummary(BaseModel):
    period_days: int
    off_hours_per_day: float | None
    off_hours_baseline: float | None
    dyskinesia_hours_per_day: float | None
    dose_adherence: float | None
    wear_time: float | None
    watch_wrist: Literal["left", "right"] | None
    last_synced_at: datetime | None
    timezone: str
    first_day: date | None
    last_day: date | None


class SymptomInterval(BaseModel):
    start: datetime
    # Older portals: the OFF risk times 4 (0 to 4). Read p_off and tremor_score instead.
    tremor: float
    tremor_low: float
    tremor_high: float
    # P(dyskinetic and awake), 0 when the model doesn't give it (older portals read this too).
    dyskinesia: float
    p_off: float | None = None              # P(OFF and awake)
    p_dyskinetic: float | None = None       # P(dyskinetic and awake)
    p_asleep: float | None = None
    tremor_score: float | None = None       # the expected diary tremor, 0 to 2
    # The server's score of the hour so far (Prediction.final false): the hour hasn't ended, or a
    # late chunk is being scored in. It's replaced as the hour goes on, so the portal shows it as
    # "so far". The phone's scores and final ones are false.
    provisional: bool = False


class DoseEvent(BaseModel):
    medicine_name: str
    scheduled_for: str | None
    taken_at: datetime | None
    # The patient pressed Skip for this scheduled dose (a dose not logged at all isn't skipped).
    skipped: bool = False


class CheckIn(BaseModel):
    requested_at: datetime
    answered_at: datetime | None
    # What the patient answered, as the pack scores it: kinesia -3 (severe akinesia) to 3 (severe
    # dyskinesia), tremor 0 to 2, and whether they said they were asleep. Null when not answered.
    kinesia: int | None = None
    tremor: int | None = None
    asleep: bool | None = None


class CheckInAnswer(BaseModel):
    # The question's id in the pack (kinesia, tremor, freezing, fall), its words, and the answer chosen
    id: str
    question: str
    answer: str


class AnsweredCheckIn(BaseModel):
    """One check-in a patient answered: for the portal's notifications, and the patient's own list."""
    id: UUID
    patient_id: UUID
    patient_name: str
    answered_at: datetime
    # The clock hour the answers describe (UTC, on the hour); null for questions about the whole day
    period_start: datetime | None
    # What made them answer: care_team_request (the care team asked), prompt (the app asked), or
    # patient (they chose to)
    trigger: str | None
    # As the pack scores them, as on the timeline's CheckIn
    kinesia: int | None = None
    tremor: int | None = None
    asleep: bool | None = None
    # Every question they answered and what they chose, in the pack's words and order
    answers: list[CheckInAnswer]
    # The model's estimate for the hour the answers describe, to set beside them; null when that
    # hour wasn't scored (or the answers aren't about an hour)
    model_p_off: float | None = None
    model_tremor_score: float | None = None
    model_p_dyskinetic: float | None = None


class WindowScores(BaseModel):
    """The model's judgement of every worn 10-s window through the day, on the same scale as the hours'
    tremor: the timeline zoomed in, down to a single window. Offsets are seconds from start (the
    day's start), oldest first. Only hours the server scored with a window model have them."""

    start: datetime
    window_seconds: int
    offsets: list[float]
    tremor: list[float]                     # older portals: P(OFF and awake) times 4
    # Each window's, as the hours': null for a window whose model doesn't give it.
    p_off: list[float | None] | None = None
    p_dyskinetic: list[float | None] | None = None
    p_asleep: list[float | None] | None = None
    tremor_score: list[float | None] | None = None


class MonitoringDay(BaseModel):
    day: date
    timezone: str
    interval_minutes: int
    off_threshold: float                    # older portals: on the tremor field's 0 to 4 scale
    off_cutoff: float = OFF_CUTOFF          # the OFF line on p_off (0 to 1)
    symptoms: list[SymptomInterval]
    doses: list[DoseEvent]
    check_ins: list[CheckIn]
    complete: bool
    windows: WindowScores | None = None


class TrendDay(BaseModel):
    day: date
    off_hours: float | None
    dyskinesia_hours: float | None
    wear_time: float


class MonitoringTrend(BaseModel):
    timezone: str
    off_hours_baseline: float | None
    days: list[TrendDay]


class RawChunk(BaseModel):
    client_id: str
    start: datetime
    end: datetime
    samples: int
    rate_hz: int
    worn_minutes: int
    received_at: datetime


class RawMovement(BaseModel):
    wrist: str | None
    units: str = "g"
    # Points a second in x, y and z: 25 up to an hour, fewer for longer windows (below 1 for a week)
    rate_hz: float
    # Milliseconds each point covers; the point is the average of the samples in it
    interval_ms: int
    start_ms: int
    x: list[float | None]
    y: list[float | None]
    z: list[float | None]
    chunks: list[RawChunk]


class DoseResponsePoint(BaseModel):
    minutes: int
    tremor: float
    tremor_low: float
    tremor_high: float


class DoseResponse(BaseModel):
    medicine_name: str | None
    period_days: int
    doses_counted: int
    off_threshold: float
    points: list[DoseResponsePoint]
    baseline_points: list[DoseResponsePoint] | None


# ---------- Helpers ----------


def get_patient(db: Session, patient_id: UUID) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")
    return patient


def patient_name(patient: Patient) -> str:
    return patient.preferred_name or patient.full_name


def staff_name(staff: dict) -> str:
    return staff.get("name") or staff.get("email") or "Care team"


def first_answer_after(db: Session, patient_id: UUID, moment: datetime) -> datetime | None:
    return db.scalar(
        select(func.min(QuestionnaireResponse.answered_at)).where(
            QuestionnaireResponse.patient_id == patient_id,
            QuestionnaireResponse.answered_at >= moment,
        )
    )


def staff_message_view(db: Session, message: MessageRow) -> Message:
    sent_at = as_utc(message.created_at)
    if message.sender == "patient":
        return Message(
            id=f"msg_{message.id}", sender="patient", sender_name=patient_name(db.get(Patient, message.patient_id)),
            kind="text", body=message.body, sent_at=sent_at, answered_at=None,
        )
    if message.type == "checkin_request":
        return Message(
            id=f"msg_{message.id}", sender="staff", sender_name="Care team", kind="check_in_request",
            body=None, sent_at=sent_at,
            answered_at=as_utc(first_answer_after(db, message.patient_id, sent_at)),
        )
    if message.title.startswith(STAFF_TITLE):
        name, body = message.title.removeprefix(STAFF_TITLE), message.body
    else:
        # Sent another way (the /dev page, a nudge): show its title too
        name, body = "Care team", f"{message.title}\n{message.body}"
    return Message(
        id=f"msg_{message.id}", sender="staff", sender_name=name, kind="text",
        body=body, sent_at=sent_at, answered_at=None,
    )


def request_view(patient: Patient, request: PatientRequest) -> Message:
    label = REQUEST_LABELS.get(request.type, request.type)
    return Message(
        id=f"req_{request.id}", sender="patient", sender_name=patient_name(patient), kind="text",
        body=f"{label}: {request.reason}", sent_at=as_utc(request.created_at), answered_at=None,
    )


def thread_of(db: Session, patient: Patient) -> list[Message]:
    staff = db.scalars(select(MessageRow).where(MessageRow.patient_id == patient.id)).all()
    # Call backs only: appointment requests have their own queue (staff_appointments)
    asked = db.scalars(
        select(PatientRequest).where(PatientRequest.patient_id == patient.id, PatientRequest.type == "call_back")
    ).all()
    messages = [staff_message_view(db, m) for m in staff] + [request_view(patient, r) for r in asked]
    return sorted(messages, key=lambda m: m.sent_at)


def unread_count(db: Session, patient_id: UUID) -> int:
    """What the patient sent (messages and call back requests) since the care team last read the thread."""
    read_at = db.scalar(select(StaffThreadRead.read_at).where(StaffThreadRead.patient_id == patient_id))
    requests = select(func.count(PatientRequest.id)).where(
        PatientRequest.patient_id == patient_id, PatientRequest.type == "call_back"
    )
    messages = select(func.count(MessageRow.id)).where(
        MessageRow.patient_id == patient_id, MessageRow.sender == "patient"
    )
    if read_at is not None:
        requests = requests.where(PatientRequest.created_at > read_at)
        messages = messages.where(MessageRow.created_at > read_at)
    return (db.scalar(requests) or 0) + (db.scalar(messages) or 0)


def can_message(patient: Patient) -> bool:
    return patient.enrollment is not None and patient.enrollment.status == "active"


def local_day_bounds(day: date, tz: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time(0), tz)
    return start.astimezone(UTC), (start + timedelta(days=1)).astimezone(UTC)


def is_waking(moment: datetime, tz: ZoneInfo) -> bool:
    return WAKING[0] <= moment.astimezone(tz).hour < WAKING[1]


def scored_hours(db: Session, patient_id: UUID, start: datetime, end: datetime) -> list[tuple[datetime, float]]:
    """(hour_start, off_risk) for each scored hour, the newest score per hour. The server's score
    (the released model, app/scoring/) is used where an hour has one, else the phone's."""
    return [(hour, risk) for hour, risk, _ in scored_hours_with_state(db, patient_id, start, end)]


def scored_hours_with_state(db: Session, patient_id: UUID, start: datetime,
                            end: datetime) -> list[tuple[datetime, float, bool]]:
    """scored_hours, and whether each hour's score is the server's provisional one (the hour so far)."""
    return [(hour, risk, p.source == "server" and not p.final)
            for hour, risk, p in newest_scores(db, patient_id, start, end)]


def newest_scores(db: Session, patient_id: UUID, start: datetime,
                  end: datetime) -> list[tuple[datetime, float, Prediction]]:
    """(hour_start, off_risk, the prediction it's from) for each scored hour: scored_hours' choice."""
    rows = db.scalars(
        select(Prediction).where(
            Prediction.patient_id == patient_id,
            Prediction.source.in_(("phone", "server")),
            Prediction.hour_start >= start,
            Prediction.hour_start < end,
        )
    ).all()
    newest: dict[datetime, tuple[float, Prediction]] = {}
    # Phone first, then server, each oldest first, so the server's newest score wins its hour.
    for p in sorted(newest_per_hour(rows), key=lambda p: (p.source == "server", as_utc(p.made_at or p.received_at))):
        risk = off_risk(p)
        if risk is not None and p.hour_start is not None:
            newest[as_utc(p.hour_start)] = (risk, p)
    return [(hour, risk, p) for hour, (risk, p) in sorted(newest.items())]


def tremor_level(risk: float) -> float:
    """An OFF risk (0 to 1) on the timeline's 0 to 4 scale, as the hours are shown."""
    return round(min(4.0, max(0.0, risk * 4)), 3)


def window_scores(scores: list[tuple[datetime, float, Prediction]], start: datetime) -> WindowScores | None:
    """Every worn window of the hours the server scored with a window model, as seconds from start:
    P(OFF and awake), P(dyskinetic and awake), P(asleep) and the expected tremor, as the model gives
    them (null where it doesn't), and the older portals' tremor (P(OFF and awake) times 4)."""
    offsets, tremor = [], []
    p_off_all, p_dys_all, p_asleep_all, tremor_all = [], [], [], []
    for hour, _, p in scores:
        windows = p.output.get("windows") if p.source == "server" and isinstance(p.output, dict) else None
        if not windows or not windows.get("p_off"):
            continue
        base = (hour - start).total_seconds()
        n = len(windows["p_off"])
        asleep = windows.get("p_asleep") or [0.0] * n
        dys = windows.get("p_dyskinetic") or [None] * n
        trem = windows.get("tremor") or [None] * n
        for t, p_off, p_asleep, p_dys, tr in zip(windows["t"], windows["p_off"], asleep, dys, trem):
            awake = 1 - p_asleep
            offsets.append(round(base + t, 1))
            tremor.append(tremor_level(p_off * awake))
            p_off_all.append(round(p_off * awake, 4))
            p_dys_all.append(None if p_dys is None else round(p_dys * awake, 4))
            p_asleep_all.append(round(p_asleep, 4))
            tremor_all.append(None if tr is None else round(tr, 4))
    if not offsets:
        return None
    return WindowScores(start=start, window_seconds=WINDOW_SECONDS, offsets=offsets, tremor=tremor,
                        p_off=p_off_all, p_dyskinetic=p_dys_all, p_asleep=p_asleep_all, tremor_score=tremor_all)


def hour_scores(risk: float, p: Prediction) -> dict:
    """An hour's model outputs for its SymptomInterval, each on its own scale; null where the model
    gives none (the phone's model gives only the OFF risk)."""
    out = p.output if p.source == "server" and isinstance(p.output, dict) else {}
    asleep = number(out.get("p_asleep"))
    awake = 1 - (asleep or 0.0)
    dys = number(out.get("p_dyskinetic"))
    tremor = number(out.get("tremor_score"))
    return {"p_off": round(risk, 4), "p_asleep": None if asleep is None else round(asleep, 4),
            "p_dyskinetic": None if dys is None else round(dys * awake, 4),
            "tremor_score": None if tremor is None else round(tremor, 4)}


def first_response_after(db: Session, patient_id: UUID, moment: datetime) -> QuestionnaireResponse | None:
    """The first check-in the patient answered at or after a moment (the answer to a request)."""
    return db.scalars(
        select(QuestionnaireResponse).where(
            QuestionnaireResponse.patient_id == patient_id, QuestionnaireResponse.answered_at >= moment,
        ).order_by(QuestionnaireResponse.answered_at).limit(1)
    ).first()


def check_in_answers(response: QuestionnaireResponse | None) -> dict:
    """What the patient answered, as the pack scores it (CheckIn's kinesia, tremor and asleep)."""
    if response is None:
        return {}
    answers = response.answers or {}
    asleep = answers.get("kinesia") == "Asleep" if "kinesia" in answers else None
    return {"kinesia": answer_score(response, "kinesia"), "tremor": answer_score(response, "tremor"), "asleep": asleep}


def answered_check_in(db: Session, response: QuestionnaireResponse, patient: Patient) -> AnsweredCheckIn:
    """A stored check-in with its questions in words, and the model's estimate for its hour."""
    questions = load_pack(response.condition)["questionnaire"]["questions"]
    given = response.answers or {}
    answers = [CheckInAnswer(id=q["id"], question=q["text"], answer=str(given[q["id"]])) for q in questions if q["id"] in given]
    model = {}
    if response.period_start is not None:
        hour = as_utc(response.period_start)
        scored = newest_scores(db, patient.id, hour, hour + timedelta(hours=1))
        if scored:
            _, risk, prediction = scored[0]
            values = hour_scores(risk, prediction)
            model = {"model_p_off": values["p_off"], "model_tremor_score": values["tremor_score"],
                     "model_p_dyskinetic": values["p_dyskinetic"]}
    return AnsweredCheckIn(
        id=response.id, patient_id=patient.id, patient_name=patient_name(patient),
        answered_at=as_utc(response.answered_at),
        period_start=as_utc(response.period_start) if response.period_start else None,
        trigger=response.trigger, answers=answers, **check_in_answers(response), **model,
    )


def off_hours_by_day(hours: list[tuple[datetime, float]], tz: ZoneInfo) -> dict[date, float]:
    days: dict[date, float] = {}
    for hour, risk in hours:
        day = hour.astimezone(tz).date()
        days.setdefault(day, 0.0)
        if risk >= OFF_CUTOFF and is_waking(hour, tz):
            days[day] += 1
    return days


def wear_by_day(db: Session, patient_id: UUID, start: datetime, end: datetime, tz: ZoneInfo) -> dict[date, float]:
    """The share of waking hours the watch was worn, for each day with any watch data."""
    rows = db.scalars(
        select(WristHour).where(
            WristHour.patient_id == patient_id, WristHour.hour_start >= start, WristHour.hour_start < end
        )
    ).all()
    worn: dict[date, int] = {}
    for row in rows:
        hour = as_utc(row.hour_start)
        day = hour.astimezone(tz).date()
        worn.setdefault(day, 0)
        if row.worn and is_waking(hour, tz):
            worn[day] += 1
    waking_hours = WAKING[1] - WAKING[0]
    return {day: min(1.0, count / waking_hours) for day, count in worn.items()}


def dose_slots(db: Session, patient_id: UUID, day: date, tz: ZoneInfo, now: datetime) -> list[DoseEvent]:
    """Each scheduled dose of the day (taken or not), then doses outside the schedule."""
    start, end = local_day_bounds(day, tz)
    medicines = db.scalars(
        select(Prescription).where(
            Prescription.patient_id == patient_id,
            Prescription.started_at < end,
            (Prescription.ended_at.is_(None)) | (Prescription.ended_at > start),
        )
    ).all()
    taken = db.scalars(
        select(DoseRow).where(
            DoseRow.patient_id == patient_id, DoseRow.status == "taken",
            DoseRow.taken_at >= start, DoseRow.taken_at < end,
        ).order_by(DoseRow.taken_at)
    ).all()
    unused = list(taken)
    # Skipped doses, by the medicine and the time they were due.
    skipped = {
        (d.medicine_id, as_utc(d.scheduled_for).replace(second=0, microsecond=0))
        for d in db.scalars(
            select(DoseRow).where(
                DoseRow.patient_id == patient_id, DoseRow.status == "skipped",
                DoseRow.scheduled_for >= start - DOSE_WINDOW, DoseRow.scheduled_for < end + DOSE_WINDOW,
            )
        )
        if d.scheduled_for is not None
    }
    slots: list[tuple[datetime, DoseEvent]] = []
    for medicine in medicines:
        for hhmm in medicine.times or []:
            try:
                hour, minute = (int(part) for part in hhmm.split(":"))
                due = datetime.combine(day, time(hour, minute), tz).astimezone(UTC)
            except ValueError:
                continue
            if due < as_utc(medicine.started_at) - DOSE_WINDOW:
                continue
            if medicine.ended_at is not None and due >= as_utc(medicine.ended_at):
                continue
            match = next(
                (d for d in unused if d.medicine_id == medicine.id and abs(as_utc(d.taken_at) - due) <= DOSE_WINDOW),
                None,
            )
            if match is not None:
                unused.remove(match)
            # A dose not due yet is still listed, as not logged
            slots.append((due, DoseEvent(
                medicine_name=medicine.name,
                scheduled_for=f"{hour:02d}:{minute:02d}",
                taken_at=as_utc(match.taken_at) if match else None,
                skipped=match is None and (medicine.id, due) in skipped,
            )))
    names = {m.id: m.name for m in medicines}
    for dose in unused:
        name = names.get(dose.medicine_id) or db.get(Prescription, dose.medicine_id).name
        slots.append((as_utc(dose.taken_at), DoseEvent(medicine_name=name, scheduled_for=None, taken_at=as_utc(dose.taken_at))))
    return [dose for _, dose in sorted(slots, key=lambda s: s[0])]


def last_synced_at(db: Session, patient_id: UUID) -> datetime | None:
    times = [
        db.scalar(select(func.max(column)).where(table.patient_id == patient_id))
        for table, column in (
            (QuestionnaireResponse, QuestionnaireResponse.received_at),
            (DoseRow, DoseRow.received_at),
            (Reading, Reading.received_at),
            (Prediction, Prediction.received_at),
            (WatchChunk, WatchChunk.received_at),
            (PatientRequest, PatientRequest.created_at),
        )
    ]
    times = [as_utc(t) for t in times if t is not None]
    return max(times) if times else None


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


# ---------- Messages ----------


@router.get("/inbox", response_model=Inbox, responses=STAFF_ERRORS)
def get_inbox(staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Every patient with messages, unread first, then the most recent."""
    patient_ids = set(db.scalars(select(MessageRow.patient_id).distinct())) | set(
        db.scalars(select(PatientRequest.patient_id).distinct())
    )
    conversations = []
    for patient_id in patient_ids:
        patient = db.get(Patient, patient_id)
        if patient.archived_at is not None:
            continue
        thread = thread_of(db, patient)
        if not thread:
            continue
        conversations.append(ConversationSummary(
            patient_id=patient.id,
            patient_name=patient_name(patient),
            unread_count=unread_count(db, patient.id),
            last_message=thread[-1],
        ))
    conversations.sort(key=lambda c: (c.unread_count == 0, -c.last_message.sent_at.timestamp()))
    return Inbox(conversations=conversations)


@router.get("/patients/{patient_id}/messages", response_model=MessageThread, responses=STAFF_ERRORS)
def get_thread(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """The conversation with one patient, oldest first."""
    patient = get_patient(db, patient_id)
    return MessageThread(patient_id=patient.id, can_message=can_message(patient), messages=thread_of(db, patient))


@router.post(
    "/patients/{patient_id}/messages",
    status_code=status.HTTP_201_CREATED,
    response_model=Message,
    responses={**STAFF_ERRORS, 409: {"description": "Not enrolled, or monitoring has ended"}},
)
def send_message(
    patient_id: UUID, body: NewMessage, staff: dict = Depends(current_staff), db: Session = Depends(get_db)
):
    """Send the patient a message. The phone gets it with GET /v1/me/messages on its next sync."""
    patient = get_patient(db, patient_id)
    if not can_message(patient):
        raise HTTPException(status.HTTP_409_CONFLICT, "This patient's app can't receive messages.")
    message = MessageRow(patient_id=patient.id, type="review", title=f"{STAFF_TITLE}{staff_name(staff)}"[:200], body=body.body)
    db.add(message)
    record(db, staff, "message.sent", patient_id=patient.id)
    db.commit()
    notify(db, patient.id, "new_message")
    return staff_message_view(db, message)


@router.post("/patients/{patient_id}/messages/read", response_model=MessagesRead, responses=STAFF_ERRORS)
def mark_read(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Mark what the patient sent as read by the care team."""
    get_patient(db, patient_id)
    row = db.get(StaffThreadRead, patient_id) or StaffThreadRead(patient_id=patient_id)
    row.read_at, row.read_by = utc_now(), staff.get("uid")
    db.add(row)
    db.commit()
    return MessagesRead(unread_count=0)


@router.post(
    "/patients/{patient_id}/check-in-requests",
    status_code=status.HTTP_201_CREATED,
    response_model=Message,
    responses={**STAFF_ERRORS, 409: {"description": "Not enrolled, monitoring has ended, or a check-in is waiting"}},
)
def request_check_in(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Ask the patient for a check-in now. The app opens the check-in from the message."""
    patient = get_patient(db, patient_id)
    if not can_message(patient):
        raise HTTPException(status.HTTP_409_CONFLICT, "This patient's app can't receive messages.")
    waiting = db.scalars(
        select(MessageRow).where(MessageRow.patient_id == patient.id, MessageRow.type == "checkin_request")
    ).all()
    if any(first_answer_after(db, patient.id, as_utc(m.created_at)) is None for m in waiting):
        raise HTTPException(status.HTTP_409_CONFLICT, "A check-in is already waiting for an answer.")
    message = MessageRow(
        patient_id=patient.id, type="checkin_request", title="Your care team asks for a check-in",
        body="Please answer a few questions about the last hour.", action={"open": "checkin"},
    )
    db.add(message)
    record(db, staff, "check_in.requested", patient_id=patient.id)
    db.commit()
    notify(db, patient.id, "checkin_requested")
    return staff_message_view(db, message)


# ---------- Monitoring ----------


def compute_summary(db: Session, patient: Patient) -> MonitoringSummary:
    """The 14-day summary. The patient list's flags (app/flags.py) come from the same numbers, so a
    patient flagged "OFF time up 1.3 h a day" shows +1.3 h on their page."""
    tz = ZoneInfo(PATIENT_TIMEZONE)
    now = utc_now()
    today = now.astimezone(tz).date()
    window_start, _ = local_day_bounds(today - timedelta(days=SUMMARY_DAYS - 1), tz)
    _, window_end = local_day_bounds(today, tz)

    off = off_hours_by_day(scored_hours(db, patient.id, window_start, window_end), tz)
    wear = wear_by_day(db, patient.id, window_start, window_end, tz)

    # Baseline: the first BASELINE_DAYS days of monitoring
    enrolled = as_utc(patient.enrollment.enrolled_at) if patient.enrollment and patient.enrollment.enrolled_at else None
    baseline = None
    if enrolled is not None:
        first = enrolled.astimezone(tz).date()
        b_start, _ = local_day_bounds(first, tz)
        _, b_end = local_day_bounds(first + timedelta(days=BASELINE_DAYS - 1), tz)
        baseline = mean(list(off_hours_by_day(scored_hours(db, patient.id, b_start, b_end), tz).values()))

    # Dose adherence over the window: scheduled doses already due, logged within an hour
    due = logged = 0
    for offset in range(SUMMARY_DAYS):
        day = today - timedelta(days=offset)
        for dose in dose_slots(db, patient.id, day, tz, now):
            if dose.scheduled_for is None:
                continue
            hour, minute = (int(p) for p in dose.scheduled_for.split(":"))
            if datetime.combine(day, time(hour, minute), tz) > now:
                continue
            due += 1
            logged += dose.taken_at is not None

    days_with_data = sorted(set(off) | set(wear))
    wrist = (patient.enrollment.watch_settings or {}).get("wrist") if patient.enrollment else None
    return MonitoringSummary(
        period_days=SUMMARY_DAYS,
        off_hours_per_day=mean(list(off.values())),
        off_hours_baseline=baseline,
        dyskinesia_hours_per_day=None,
        dose_adherence=round(logged / due, 3) if due else None,
        wear_time=mean(list(wear.values())),
        watch_wrist=wrist if wrist in ("left", "right") else None,
        last_synced_at=last_synced_at(db, patient.id),
        timezone=PATIENT_TIMEZONE,
        first_day=days_with_data[0] if days_with_data else None,
        last_day=(today if can_message(patient) else days_with_data[-1]) if days_with_data else None,
    )


@router.get("/patients/{patient_id}/monitoring/summary", response_model=MonitoringSummary, responses=STAFF_ERRORS)
def monitoring_summary(patient_id: UUID, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Averages over the last 14 days, and when the phone last sent anything."""
    return compute_summary(db, get_patient(db, patient_id))


@router.get("/check-ins", response_model=list[AnsweredCheckIn], responses=STAFF_ERRORS)
def answered_check_ins(
    patient_id: UUID | None = None,
    since: datetime | None = None,
    limit: int = Query(30, ge=1, le=200),
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """The check-ins patients answered, newest first: every patient's (the portal's notifications),
    or one patient's. `since` keeps only those answered after it."""
    query = select(QuestionnaireResponse, Patient).join(Patient, Patient.id == QuestionnaireResponse.patient_id)
    if patient_id is not None:
        get_patient(db, patient_id)
        query = query.where(QuestionnaireResponse.patient_id == patient_id)
    else:
        # The notifications leave out archived patients; their own page still lists theirs.
        query = query.where(Patient.archived_at.is_(None))
    if since is not None:
        query = query.where(QuestionnaireResponse.answered_at > since)
    rows = db.execute(query.order_by(QuestionnaireResponse.answered_at.desc()).limit(limit)).all()
    return [answered_check_in(db, response, patient) for response, patient in rows]


@router.get("/patients/{patient_id}/monitoring/days/{day}", response_model=MonitoringDay, responses=STAFF_ERRORS)
def monitoring_day(patient_id: UUID, day: date, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """One day: the model's score for each hour, the doses, and the check-ins."""
    patient = get_patient(db, patient_id)
    tz = ZoneInfo(PATIENT_TIMEZONE)
    now = utc_now()
    start, end = local_day_bounds(day, tz)

    symptoms = []
    scores = newest_scores(db, patient.id, start, end)
    for hour, risk, p in scores:
        tremor = tremor_level(risk)
        values = hour_scores(risk, p)
        symptoms.append(SymptomInterval(start=hour, tremor=tremor, tremor_low=tremor, tremor_high=tremor,
                                        dyskinesia=values["p_dyskinetic"] or 0.0, **values,
                                        provisional=p.source == "server" and not p.final))

    check_ins = []
    requests = db.scalars(
        select(MessageRow).where(
            MessageRow.patient_id == patient.id, MessageRow.type == "checkin_request",
            MessageRow.created_at >= start, MessageRow.created_at < end,
        )
    ).all()
    answered_requests = set()
    for request in requests:
        asked = as_utc(request.created_at)
        response = first_response_after(db, patient.id, asked)
        answer = as_utc(response.answered_at) if response else None
        answered_requests.add(answer)
        check_ins.append(CheckIn(requested_at=asked, answered_at=answer, **check_in_answers(response)))
    for response in db.scalars(
        select(QuestionnaireResponse).where(
            QuestionnaireResponse.patient_id == patient.id,
            QuestionnaireResponse.answered_at >= start, QuestionnaireResponse.answered_at < end,
        )
    ):
        answered = as_utc(response.answered_at)
        if answered in answered_requests:
            continue
        asked = as_utc(response.period_end) if response.period_end else answered
        check_ins.append(CheckIn(requested_at=min(asked, answered), answered_at=answered,
                                 **check_in_answers(response)))
    check_ins.sort(key=lambda c: c.requested_at)

    return MonitoringDay(
        day=day,
        timezone=PATIENT_TIMEZONE,
        interval_minutes=60,
        off_threshold=OFF_CUTOFF * 4,
        symptoms=symptoms,
        doses=dose_slots(db, patient.id, day, tz, now),
        check_ins=check_ins,
        complete=end <= now,
        windows=window_scores(scores, start),
    )


@router.get("/patients/{patient_id}/monitoring/trend", response_model=MonitoringTrend, responses=STAFF_ERRORS)
def monitoring_trend(
    patient_id: UUID,
    days: int = Query(default=28, ge=1, le=90),
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """OFF hours and wear time for each of the last `days` days with data, oldest first."""
    patient = get_patient(db, patient_id)
    tz = ZoneInfo(PATIENT_TIMEZONE)
    today = utc_now().astimezone(tz).date()
    start, _ = local_day_bounds(today - timedelta(days=days - 1), tz)
    _, end = local_day_bounds(today, tz)
    off = off_hours_by_day(scored_hours(db, patient.id, start, end), tz)
    wear = wear_by_day(db, patient.id, start, end, tz)
    summary = compute_summary(db, patient)
    return MonitoringTrend(
        timezone=PATIENT_TIMEZONE,
        off_hours_baseline=summary.off_hours_baseline,
        days=[
            TrendDay(day=d, off_hours=off.get(d), dyskinesia_hours=None, wear_time=wear.get(d, 0.0))
            for d in sorted(set(off) | set(wear))
        ],
    )


def main_medicine(db: Session, patient_id: UUID) -> Prescription | None:
    """The patient's main Parkinson's medicine now: levodopa if prescribed, else the one taken most often."""
    current = db.scalars(
        select(Prescription).where(Prescription.patient_id == patient_id, Prescription.ended_at.is_(None))
    ).all()
    if not current:
        return None
    named = [m for m in current if any(word in m.name.lower() for word in MAIN_MEDICINE_NAMES)]
    return max(named or current, key=lambda m: len(m.times or []))


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * share
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def response_points(db: Session, patient_id: UUID, name: str, start: datetime, end: datetime) -> tuple[list[DoseResponsePoint], int]:
    """The average tremor estimate at each step around the doses taken of this medicine (matched by
    name, since a new prescription gives medicines new ids), with its 10th to 90th percentile."""
    medicine_ids = select(Prescription.id).where(Prescription.patient_id == patient_id, Prescription.name == name)
    doses = db.scalars(
        select(DoseRow).where(
            DoseRow.patient_id == patient_id,
            DoseRow.medicine_id.in_(medicine_ids),
            DoseRow.status == "taken",
            DoseRow.taken_at >= start,
            DoseRow.taken_at < end,
        )
    ).all()
    if not doses:
        return [], 0
    reach = timedelta(minutes=DOSE_RESPONSE_MINUTES[-1] + 60)
    hours = dict(scored_hours(db, patient_id, start - timedelta(hours=2), end + reach))
    by_step: dict[int, list[float]] = {minutes: [] for minutes in DOSE_RESPONSE_MINUTES}
    counted = 0
    for dose in doses:
        taken = as_utc(dose.taken_at)
        found = False
        for minutes in DOSE_RESPONSE_MINUTES:
            moment = taken + timedelta(minutes=minutes)
            risk = hours.get(moment.replace(minute=0, second=0, microsecond=0))
            if risk is not None:
                by_step[minutes].append(min(4.0, max(0.0, risk * 4)))
                found = True
        counted += found
    points = [
        DoseResponsePoint(
            minutes=minutes,
            tremor=round(sum(values) / len(values), 3),
            tremor_low=round(percentile(values, 0.1), 3),
            tremor_high=round(percentile(values, 0.9), 3),
        )
        for minutes, values in by_step.items()
        if values
    ]
    return points, counted


RAW_RATE_HZ = 25
# The most points one answer holds per axis: an hour at 25 a second. Longer windows average
# longer stretches, so a week's answer is about the size of an hour's.
RAW_MAX_POINTS = 3600 * RAW_RATE_HZ
RAW_MAX_MINUTES = 7 * 24 * 60


def raw_interval_ms(minutes: int) -> int:
    """Milliseconds a point covers: 40 (25 a second) up to an hour, then longer, in whole
    multiples of 40, so the window holds about RAW_MAX_POINTS points (a little more, as
    a chunk that ended in it can start before it)."""
    base = 1000 // RAW_RATE_HZ
    return base * max(1, math.ceil(minutes * 60_000 / RAW_MAX_POINTS / base))


@router.get("/patients/{patient_id}/monitoring/raw", response_model=RawMovement, responses=STAFF_ERRORS)
def monitoring_raw(
    patient_id: UUID,
    minutes: int = Query(default=30, ge=1, le=RAW_MAX_MINUTES),
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """The raw wrist samples of the chunks that ended in the last `minutes` minutes (up to a
    week), in g, joined in time order. Each point is the average of the samples in its
    `interval_ms`: 40 ms (25 a second) up to an hour, longer after that, so the answer stays
    the size of an hour's. A stretch with no chunk is null."""
    patient = get_patient(db, patient_id)
    since = utc_now() - timedelta(minutes=minutes)
    interval = raw_interval_ms(minutes)
    rows = db.scalars(
        select(WatchChunk)
        .where(WatchChunk.patient_id == patient.id, WatchChunk.end >= since)
        .order_by(WatchChunk.start_ms, WatchChunk.end)
    ).all()

    # (sample times in ms, x, y, z in g) for each chunk that can be read
    pieces = []
    used = []
    for row in rows:
        try:
            header, xyz = read_chunk(row.data)
        except BadChunk:
            continue
        times = header["start_ms"] + np.arange(header["samples"]) * 1000 / header["rate_hz"]
        pieces.append((times, xyz.astype(float) / header["counts_per_g"]))
        used.append(row)
    if not pieces:
        return RawMovement(
            wrist=None, rate_hz=1000 / interval, interval_ms=interval, start_ms=0, x=[], y=[], z=[], chunks=[]
        )

    # Points on a grid of `interval` from the first chunk's start: each is the mean of its samples
    start_ms = int(min(t[0] for t, _ in pieces) // interval * interval)
    size = int((max(t[-1] for t, _ in pieces) - start_ms) // interval) + 1
    sums = np.zeros((size, 3))
    counts = np.zeros(size)
    for times, g in pieces:
        slot = ((times - start_ms) // interval).astype(int)
        np.add.at(sums, slot, g)
        np.add.at(counts, slot, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = sums / counts[:, None]
    values = np.where(counts[:, None] == 0, None, np.round(grid, 5)).tolist()

    return RawMovement(
        wrist=used[-1].wrist,
        rate_hz=1000 / interval,
        interval_ms=interval,
        start_ms=start_ms,
        x=[v[0] for v in values],
        y=[v[1] for v in values],
        z=[v[2] for v in values],
        chunks=[
            RawChunk(
                client_id=r.client_id, start=as_utc(r.start), end=as_utc(r.end), samples=r.samples,
                rate_hz=r.rate_hz, worn_minutes=r.worn_minutes, received_at=as_utc(r.received_at),
            )
            for r in used
        ],
    )


@router.get("/patients/{patient_id}/monitoring/dose-response", response_model=DoseResponse, responses=STAFF_ERRORS)
def monitoring_dose_response(
    patient_id: UUID,
    days: int = Query(default=14, ge=1, le=90),
    staff: dict = Depends(current_staff),
    db: Session = Depends(get_db),
):
    """The tremor estimate from an hour before a dose of the main Parkinson's medicine to five hours
    after, averaged over the last `days` days, and over the first week as the baseline. Hourly, like
    the model; an hour with no score is left out."""
    patient = get_patient(db, patient_id)
    tz = ZoneInfo(PATIENT_TIMEZONE)
    medicine = main_medicine(db, patient.id)
    empty = DoseResponse(
        medicine_name=medicine.name if medicine else None, period_days=days, doses_counted=0,
        off_threshold=OFF_CUTOFF * 4, points=[], baseline_points=None,
    )
    if medicine is None:
        return empty
    today = utc_now().astimezone(tz).date()
    start, _ = local_day_bounds(today - timedelta(days=days - 1), tz)
    _, end = local_day_bounds(today, tz)
    points, counted = response_points(db, patient.id, medicine.name, start, end)

    baseline = None
    enrolled = as_utc(patient.enrollment.enrolled_at) if patient.enrollment and patient.enrollment.enrolled_at else None
    if enrolled is not None:
        first = enrolled.astimezone(tz).date()
        b_start, _ = local_day_bounds(first, tz)
        _, b_end = local_day_bounds(first + timedelta(days=BASELINE_DAYS - 1), tz)
        baseline_points, _ = response_points(db, patient.id, medicine.name, b_start, b_end)
        baseline = baseline_points or None
    return empty.model_copy(update={"doses_counted": counted, "points": points, "baseline_points": baseline})
