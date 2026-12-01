import base64
import binascii
import logging
import math
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth import STAFF_ROLES, current_enrollment, firebase_user
from app.chunk_copies import chunk_copies
from app.config import settings
from app.db import get_db
from app.medicines import prescribed_medicines
from app.models import (
    Alert,
    DoseEvent,
    Enrollment,
    LabResult,
    Message,
    ModelStatus,
    ModelVersion,
    PatientRequest,
    Prediction,
    Prescription,
    ProfileChange,
    QuestionnaireResponse,
    Reading,
    Recording,
    WatchChunk,
    WristHour,
    as_utc,
    utc_now,
)
from app.packs import check_answers, fired_rules, load_pack
from app.phone_models import assigned_model, downloadable_model_ids, model_entry, model_file
from app.patient_data import (
    appointments_for,
    care_plan_settings,
    end_monitoring,
    lab_view,
    message_view,
    care_team_for,
    parse_public_id,
    request_view,
    stored_client_ids,
)
from app.scoring.engine_scores import reopen_hours
from app.schemas import (
    CarePlanResponse,
    DosesSaved,
    DoseUpload,
    EnrollRequest,
    EnrollResponse,
    LabList,
    MessageList,
    MessageOut,
    PatientMessageCreate,
    PhoneModelList,
    ModelStatusUpload,
    PredictionUpload,
    ProfileOut,
    ProfileResponse,
    ProfileUpdate,
    PushTokenRequest,
    ReadingUpload,
    RecordingSaved,
    RecordingUpload,
    RequestCreate,
    RequestCreated,
    RequestList,
    ResponseSaved,
    ResponseUpload,
    StopSharingRequest,
    UploadResult,
    WatchChunkSaved,
    WatchChunkUpload,
    WristHourList,
)
from app.watch import BadChunk, decode_chunk, sha256_hex
from app.security import hash_secret, normalize_code
from app.wrist_hours import update_hours_near, wrist_hour_view

logger = logging.getLogger("mednova.watch")

router = APIRouter(prefix="/v1", tags=["Patient app"])

# One message for unknown, used and expired codes alike, so someone trying codes
# learns nothing about which ones exist
INVALID_CODE = "This code is invalid or has expired. Ask your care team for a new one."

# What every endpoint behind current_enrollment (app/auth.py) can answer. The 403 for
# ended monitoring is also the app's cue to delete what it holds on the phone.
PATIENT_ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Account not linked to a patient, or monitoring ended"},
}


@router.post(
    "/enroll",
    response_model=EnrollResponse,
    responses={
        400: {"description": "Code invalid, already used, or expired"},
        401: {"description": "Not signed in to Firebase"},
        403: {"description": "Staff account, or email not verified (if required)"},
        409: {"description": "This account is already linked to a patient"},
    },
)
def enroll(
    body: EnrollRequest,
    user: dict = Depends(firebase_user),
    db: Session = Depends(get_db),
):
    """First login: link the signed-in Firebase account to a patient,
    using the one-time code from the discharge sheet."""
    uid = user["uid"]

    # Staff accounts are for the care portal, not for patients
    if user.get("role") in STAFF_ROLES:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Staff accounts can't be linked to a patient.")

    if settings.require_verified_email and not user.get("email_verified", False):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Please verify your email address first.")

    # One account can only be linked to one patient
    if db.scalar(select(Enrollment).where(Enrollment.firebase_uid == uid)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This account is already linked to a patient.")

    # Find the enrollment with this code
    code_hash = hash_secret(normalize_code(body.code))
    enrollment = db.scalar(select(Enrollment).where(Enrollment.code_hash == code_hash))

    # Unknown or already used code
    if enrollment is None or enrollment.status != "pending":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_CODE)

    # Expired code
    expires = enrollment.code_expires_at
    if expires is not None and expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    if expires is None or expires < datetime.now(UTC):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_CODE)

    # Link the account and use up the code
    enrollment.firebase_uid = uid
    enrollment.status = "active"
    enrollment.enrolled_at = utc_now()
    enrollment.code_hash = None
    enrollment.code_expires_at = None
    db.commit()

    patient = enrollment.patient
    return EnrollResponse(
        patient_name=patient.full_name,
        conditions=patient.conditions,
        monitoring_days=enrollment.monitoring_days,
    )


@router.post("/me/push-token", status_code=status.HTTP_204_NO_CONTENT, responses=PATIENT_ERRORS)
def save_push_token(
    body: PushTokenRequest,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save this phone's Firebase Cloud Messaging token, so the API can send
    it notifications. The app calls this after enrolling, and again whenever
    Firebase gives the phone a new token."""
    enrollment.push_token = body.push_token
    enrollment.push_token_updated_at = utc_now()
    db.commit()


@router.get("/me/care-plan", response_model=CarePlanResponse, responses=PATIENT_ERRORS)
def get_care_plan(
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Everything the app needs to look after this patient: their diseases,
    one condition pack per disease (what data to read, which questions to ask,
    which safety rules to run), their current medicines with dose times, their
    care team and appointments, and settings such as how the watch records.
    Lab results come from GET /v1/me/labs."""
    patient = enrollment.patient
    return CarePlanResponse(
        patient_name=patient.full_name,
        conditions=patient.conditions,
        monitoring_days=enrollment.monitoring_days,
        enrolled_at=enrollment.enrolled_at,
        packs=[load_pack(condition) for condition in patient.conditions],
        care_team=care_team_for(enrollment),
        prescriptions=prescribed_medicines(db, patient.id),
        appointments=appointments_for(db, patient.id),
        settings=care_plan_settings(enrollment),
    )


@router.post(
    "/me/recordings",
    status_code=status.HTTP_201_CREATED,
    response_model=RecordingSaved,
    responses={
        **PATIENT_ERRORS,
        403: {"description": "Not linked to a patient, monitoring ended, or not a Parkinson's patient"},
    },
)
def upload_recording(
    body: RecordingUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save one movement task recorded by the watch (accelerometer samples).
    Only for patients monitored for Parkinson's."""
    if "parkinsons" not in enrollment.patient.conditions:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "Movement recordings are only for Parkinson's patients."
        )

    recording = Recording(
        patient_id=enrollment.patient_id,
        device=body.device,
        wrist=body.wrist,
        side=body.side,
        task=body.task,
        task_start=body.task_start,
        task_end=body.task_end,
        sampling_rate_hz=body.sampling_rate_hz,
        samples=[sample.model_dump() for sample in body.samples],
    )
    db.add(recording)
    db.commit()
    return RecordingSaved(id=recording.id, sample_count=len(body.samples))


def on_the_hour(moment: datetime) -> bool:
    """True for a time exactly on a UTC clock hour, like 14:00:00. Hours are
    matched by equality, so 14:00:03 would match nothing."""
    moment = moment.astimezone(UTC)
    return moment.minute == 0 and moment.second == 0 and moment.microsecond == 0


@router.post(
    "/me/responses",
    status_code=status.HTTP_201_CREATED,
    response_model=ResponseSaved,
    responses={
        **PATIENT_ERRORS,
        422: {"description": "Not one of this patient's conditions, answers that don't fit the pack, NaN or "
                             "Infinity in them, or a period_start after answered_at or not on the hour"},
    },
)
def upload_responses(
    body: ResponseUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save the patient's answers to one condition's check-in questions.

    A pack that asks about one hour has period_start, the UTC hour the answers
    describe (14:00 for 14:00 to 15:00), so they can be matched with that
    hour's prediction. The same client_id sent again answers with the first
    check-in. Answers that set off one of the pack's safety rules (a fall)
    open an alert for the care team, once."""
    if body.condition not in enrollment.patient.conditions:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "This patient isn't monitored for that condition."
        )

    # JSON reads NaN and Infinity, but the database's JSON columns can't store them
    if has_bad_number(body.answers):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Answers can't be NaN or Infinity.")
    pack = load_pack(body.condition)
    problem = check_answers(pack, body.answers)
    if problem:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problem)

    answered_at = as_utc(body.answered_at)
    period_start = as_utc(body.period_start) if body.period_start else None
    if period_start is not None and period_start > answered_at:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "period_start is after answered_at.")
    if period_start is not None and not on_the_hour(period_start):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "period_start must be on the hour, like 14:00.")

    def earlier():
        return db.scalar(
            select(QuestionnaireResponse).where(
                QuestionnaireResponse.patient_id == enrollment.patient_id,
                QuestionnaireResponse.client_id == body.client_id,
            )
        )

    # Sent before and its answer lost: give the first answer again, and open no second alert
    saved = earlier() if body.client_id else None
    if saved is None:
        saved = QuestionnaireResponse(
            patient_id=enrollment.patient_id,
            client_id=body.client_id,
            condition=body.condition,
            pack_version=pack["version"],
            answers=body.answers,
            trigger=body.trigger,
            answered_at=answered_at,
            period_start=period_start,
            period_end=period_start + timedelta(hours=1) if period_start else None,
        )
        db.add(saved)
        # The alerts go in the same commit as the check-in, so a stored check-in always has
        # its alerts, and a check-in dropped below as a duplicate takes its alerts with it
        for rule in fired_rules(pack, body.answers):
            db.add(Alert(
                patient_id=enrollment.patient_id,
                kind="safety_rule",
                rule_id=rule.get("id"),
                reason=f"Check-in: {rule['when']}",
            ))
        try:
            db.commit()
        except IntegrityError:
            # The same check-in arrived twice at once; the other call stored it
            db.rollback()
            saved = earlier()
    return ResponseSaved(id=saved.id, condition=saved.condition, pack_version=saved.pack_version)


@router.post(
    "/me/doses",
    status_code=status.HTTP_201_CREATED,
    response_model=DosesSaved,
    responses={**PATIENT_ERRORS, 422: {"description": "A medicine that isn't this patient's"}},
)
def upload_doses(
    body: DoseUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save the doses the patient logged: taken (and when), or skipped. The name and
    dose come from the prescription, so the phone sends only which medicine and when.
    The same client_id again corrects the dose, or with status "undone" removes it."""
    sent_ids = {dose.medicine_id for dose in body.doses}

    # Which of these medicines were prescribed to this patient (now or earlier)
    own_ids = set(
        db.scalars(
            select(Prescription.id).where(
                Prescription.patient_id == enrollment.patient_id,
                Prescription.id.in_(sent_ids),
            )
        )
    )
    # Earlier prescriptions count, so a dose logged before the care team changed the
    # prescription (every medicine then gets a new id) and sent after is still kept.
    # A medicine that was never this patient's fails the whole batch.
    if sent_ids - own_ids:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "One or more medicines aren't on this patient's prescription."
        )

    # A dose is stored once per client_id: sent again, it replaces what was stored (a corrected
    # time, skipped then taken), and "undone" removes it. In order, so the last word wins.
    ids = {dose.client_id for dose in body.doses if dose.client_id}
    stored = {
        row.client_id: row
        for row in db.scalars(
            select(DoseEvent).where(DoseEvent.patient_id == enrollment.patient_id, DoseEvent.client_id.in_(ids))
        )
    } if ids else {}
    for dose in body.doses:
        row = stored.get(dose.client_id) if dose.client_id else None
        if dose.status == "undone":
            if row is not None:
                if row in db.new:
                    db.expunge(row)   # added earlier in this batch, not written yet
                else:
                    db.delete(row)
                del stored[dose.client_id]
            continue
        if row is None:
            row = DoseEvent(patient_id=enrollment.patient_id, client_id=dose.client_id)
            db.add(row)
            if dose.client_id:
                stored[dose.client_id] = row
        row.medicine_id = dose.medicine_id
        row.status = dose.status
        row.taken_at = dose.taken_at
        row.scheduled_for = dose.scheduled_for
        row.received_at = utc_now()
    db.commit()
    return DosesSaved(saved=len(body.doses))


# ---------- What the care team sends the phone ----------

MESSAGES_PER_CALL = 50


@router.get("/me/messages", response_model=MessageList, responses=PATIENT_ERRORS)
def get_messages(
    after: str | None = Query(default=None, description="The newest message id the app has, like msg_121"),
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The patient's thread, oldest first, at most 50 at a time: the care team's
    messages and the patient's own (sender tells them apart). With after, only
    the newer ones, and has_more says whether to ask again. Without it, the
    newest 50."""
    after_number = parse_public_id("msg", after)
    query = select(Message).where(Message.patient_id == enrollment.patient_id)

    # Without after (the app has no messages yet), the newest page, so a long thread
    # opens on what is current rather than on its first 50
    if after_number is None:
        newest = db.scalars(query.order_by(Message.id.desc()).limit(MESSAGES_PER_CALL)).all()
        return MessageList(messages=[message_view(m) for m in reversed(newest)], has_more=False)

    # One more than a page, only to learn whether there are more
    rows = db.scalars(
        query.where(Message.id > after_number).order_by(Message.id).limit(MESSAGES_PER_CALL + 1)
    ).all()
    return MessageList(
        messages=[message_view(m) for m in rows[:MESSAGES_PER_CALL]],
        has_more=len(rows) > MESSAGES_PER_CALL,
    )


@router.post(
    "/me/messages",
    status_code=status.HTTP_201_CREATED,
    response_model=MessageOut,
    responses={**PATIENT_ERRORS, 200: {"model": MessageOut, "description": "Sent before: the first copy"}},
)
def send_patient_message(
    body: PatientMessageCreate,
    response: Response,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The patient writes to the care team. It shows in the care portal's thread
    as unread, and comes back in GET /v1/me/messages with sender "patient". The
    same client_id sent again returns the first copy with 200."""
    earlier = db.scalar(
        select(Message).where(
            Message.patient_id == enrollment.patient_id,
            Message.sender == "patient",
            Message.client_id == body.client_id,
        )
    )
    if earlier is None:
        earlier = Message(
            patient_id=enrollment.patient_id,
            type="patient",
            sender="patient",
            client_id=body.client_id,
            title="",
            body=body.body,
            action=None,
        )
        db.add(earlier)
        db.commit()
    else:
        response.status_code = status.HTTP_200_OK
    return message_view(earlier)



@router.get("/me/labs", response_model=LabList, responses=PATIENT_ERRORS)
def get_labs(
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The patient's lab results, newest first."""
    rows = db.scalars(
        select(LabResult)
        .where(LabResult.patient_id == enrollment.patient_id)
        .order_by(LabResult.collected_on.desc(), LabResult.id.desc())
    )
    return LabList(labs=[lab_view(row) for row in rows])


@router.get(
    "/me/labs/{lab_id}/file",
    response_class=Response,
    responses={
        **PATIENT_ERRORS,
        200: {"content": {"application/pdf": {}}, "description": "The lab report"},
        404: {"description": "No such lab result for this patient, or it has no file"},
    },
)
def get_lab_file(
    lab_id: str,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The lab report as a PDF."""
    number = parse_public_id("lab", lab_id)
    lab = db.get(LabResult, number) if number is not None else None
    # Another patient's lab answers 404, the same as a missing one, so ids can't be probed
    if lab is None or lab.patient_id != enrollment.patient_id or lab.file is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This result has no file.")
    return Response(content=lab.file, media_type="application/pdf")


# ---------- What the patient changes or asks for ----------


@router.post(
    "/me/requests",
    status_code=status.HTTP_201_CREATED,
    response_model=RequestCreated,
    responses={**PATIENT_ERRORS, 200: {"model": RequestCreated, "description": "Sent before: the first request"}},
)
def create_request(
    body: RequestCreate,
    response: Response,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The patient asks for an appointment, an urgent appointment, or a call
    back. The same client_id sent again returns the first request with 200."""
    earlier = db.scalar(
        select(PatientRequest).where(
            PatientRequest.patient_id == enrollment.patient_id,
            PatientRequest.client_id == body.client_id,
        )
    )
    if earlier is None:
        earlier = PatientRequest(
            patient_id=enrollment.patient_id,
            client_id=body.client_id,
            type=body.type,
            reason=body.reason,
            preferred_times=[as_utc_iso(moment) for moment in body.preferred_times],
        )
        db.add(earlier)
        db.commit()
    else:
        response.status_code = status.HTTP_200_OK

    view = request_view(earlier)
    return RequestCreated(request_id=view.request_id, status=view.status, created_at=view.created_at)


def as_utc_iso(moment: datetime) -> str:
    """A time as ISO 8601 text in UTC, for the JSON column preferred_times, which
    can't hold a datetime. A time without a zone is taken as UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat()


@router.get("/me/requests", response_model=RequestList, responses=PATIENT_ERRORS)
def get_requests(
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The patient's requests and what the care team did about each, oldest first."""
    rows = db.scalars(
        select(PatientRequest)
        .where(PatientRequest.patient_id == enrollment.patient_id)
        .order_by(PatientRequest.id)
    )
    return RequestList(requests=[request_view(row) for row in rows])


@router.patch("/me/profile", response_model=ProfileResponse, responses=PATIENT_ERRORS)
def update_profile(
    body: ProfileUpdate,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Change the patient's phone, preferred name, or email. Send only what
    changes. The version goes up by one on each change."""
    patient = enrollment.patient
    # Only the fields the app sent. The phone number can't be empty in the patients
    # table, so null is refused for it; preferred_name and email may be cleared.
    sent = body.model_dump(exclude_unset=True)
    if sent.get("phone", "") is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The phone number can't be removed.")

    # Only real changes are kept, as one ProfileChange for the care team to see, and the
    # version goes up once per call however many fields changed
    changes = {field: value for field, value in sent.items() if getattr(patient, field) != value}
    if changes:
        for field, value in changes.items():
            setattr(patient, field, value)
        patient.profile_version += 1
        db.add(ProfileChange(patient_id=patient.id, changes=changes, version=patient.profile_version))
        db.commit()

    return ProfileResponse(
        patient=ProfileOut(
            first_name=patient.full_name.split()[0] if patient.full_name.split() else "",
            preferred_name=patient.preferred_name,
            phone=patient.phone,
            email=patient.email,
        ),
        version=patient.profile_version,
    )


@router.post("/me/stop-sharing", status_code=status.HTTP_204_NO_CONTENT, responses=PATIENT_ERRORS)
def stop_sharing(
    body: StopSharingRequest | None = None,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The patient stops sharing. Monitoring ends at once: every later call
    from this account answers 403, and the app deletes what it holds."""
    # end_monitoring also forgets the push token, so nothing more is pushed to this
    # phone. What the phone sent stays on the server for DATA_RETENTION_DAYS, then the
    # nightly end-and-purge job deletes it (app/retention.py).
    end_monitoring(enrollment, (body or StopSharingRequest()).reason)
    db.commit()


# ---------- What the phone uploads in batches ----------

# Readings that happen at one moment, and readings over a period
POINT_METRICS = {"blood_glucose", "weight", "oxygen_saturation", "resting_heart_rate", "respiratory_rate"}
PERIOD_METRICS = {"heart_rate", "steps", "sleep_session"}
KNOWN_METRICS = POINT_METRICS | PERIOD_METRICS | {"blood_pressure"}

# Built once and reused for every item: upload items are plain dicts, so their times
# are read here with Pydantic's own datetime rules rather than by a schema
moment = TypeAdapter(datetime)


def parse_time(value) -> datetime | None:
    """An ISO 8601 time from an upload item, in UTC, or None when missing or unreadable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = moment.validate_python(value)
    except ValidationError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def check_reading(item: dict) -> tuple[str | None, dict]:
    """A reject code for one reading, or None and its times when it can be stored."""
    metric = item.get("metric")
    if metric not in KNOWN_METRICS:
        return "UNKNOWN_METRIC", {}

    if metric in PERIOD_METRICS:
        times = {"start": parse_time(item.get("start")), "end": parse_time(item.get("end"))}
        if times["start"] is None or times["end"] is None:
            return "MISSING_FIELD", {}
        return None, times

    times = {"time": parse_time(item.get("time"))}
    if times["time"] is None:
        return "MISSING_FIELD", {}
    needed = ("systolic", "diastolic") if metric == "blood_pressure" else ("value",)
    if any(item.get(field) is None for field in needed):
        return "MISSING_FIELD", {}
    return None, times


def has_bad_number(value) -> bool:
    """NaN or Infinity anywhere in an item. JSON reads them, but the database's
    JSON columns can't store them, so one would fail the whole batch."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(has_bad_number(v) for v in value.values())
    if isinstance(value, list):
        return any(has_bad_number(v) for v in value)
    return False


def store_batch(db: Session, model, patient_id, items: list[dict], check, make_row) -> UploadResult:
    """Check each item on its own, store the good ones once each, and say why
    the others weren't stored. An item already stored counts as accepted."""
    # One query for the client ids already stored. seen then grows as items are added, so
    # an item repeated within the same batch is stored once too. An item already stored
    # still counts as accepted, so a resend after a lost reply reads as a success.
    client_ids = [item.get("client_id") if isinstance(item, dict) else None for item in items]
    seen = stored_client_ids(db, model, patient_id, [c for c in client_ids if isinstance(c, str)])
    accepted, rejected = 0, []

    for index, item in enumerate(items):
        client_id = client_ids[index] if isinstance(client_ids[index], str) else None
        if not isinstance(item, dict):
            code, fields = "BAD_ITEM", {}
        elif has_bad_number(item):
            code, fields = "BAD_NUMBER", {}
        else:
            code, fields = check(item)
        if code is None and client_id is not None and len(client_id) > 128:
            code = "BAD_CLIENT_ID"
        if code:
            rejected.append({"index": index, "client_id": client_id, "code": code})
            continue
        accepted += 1
        if client_id is not None and client_id in seen:
            continue
        if client_id is not None:
            seen.add(client_id)
        db.add(make_row(item, client_id, fields))

    try:
        db.commit()
    except IntegrityError:
        # The same items arrived twice at once; the other call stored them
        db.rollback()
    return UploadResult(accepted=accepted, rejected=rejected)


@router.post(
    "/me/readings",
    status_code=status.HTTP_201_CREATED,
    response_model=UploadResult,
    responses=PATIENT_ERRORS,
)
def upload_readings(
    body: ReadingUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save health readings from Health Connect or typed in, at most 500 per call.

    Each item has a metric and either a time (blood_glucose, weight,
    oxygen_saturation, resting_heart_rate, respiratory_rate, blood_pressure)
    or a start and end (heart_rate, steps, sleep_session). Items with an
    unknown metric (UNKNOWN_METRIC), without their times or values
    (MISSING_FIELD), or with NaN or Infinity in them (BAD_NUMBER) are listed
    in rejected; the others are stored. Values
    aren't range-checked here, since the phone already does."""

    def make_row(item, client_id, times):
        return Reading(
            patient_id=enrollment.patient_id,
            client_id=client_id,
            metric=item["metric"],
            payload=item,
            **times,
        )

    return store_batch(db, Reading, enrollment.patient_id, body.readings, check_reading, make_row)


def check_prediction(item: dict) -> tuple[str | None, dict]:
    """A reject code for one prediction, or None and its times. It needs a model_id;
    hour_start, when it can be read, must be on the hour. A made_at or hour_start
    that can't be read is stored as empty rather than rejected."""
    model_id = item.get("model_id")
    if not isinstance(model_id, str) or not model_id or len(model_id) > 100:
        return "MISSING_FIELD", {}
    hour_start = parse_time(item.get("hour_start"))
    if hour_start is not None and not on_the_hour(hour_start):
        return "NOT_ON_THE_HOUR", {}
    return None, {
        "made_at": parse_time(item.get("made_at")),
        "hour_start": hour_start,
    }


@router.post(
    "/me/predictions",
    status_code=status.HTTP_201_CREATED,
    response_model=UploadResult,
    responses=PATIENT_ERRORS,
)
def upload_predictions(
    body: PredictionUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save what the model on the phone worked out, with its inputs, at most 500 per call.

    hour_start, when sent, is the UTC hour the model scored (14:00 for 14:00 to
    15:00), so it can be matched with that hour's check-in. One that isn't on
    the hour is rejected (NOT_ON_THE_HOUR), as is one with NaN or Infinity in
    it (BAD_NUMBER)."""

    def make_row(item, client_id, fields):
        # output is kept only in the phone model's shape, a list; anything else stays in
        # payload alone. pack_id is cut to fit its column rather than failing the batch.
        pack_id = item.get("pack_id")
        output = item.get("output")
        return Prediction(
            patient_id=enrollment.patient_id,
            client_id=client_id,
            model_id=item["model_id"],
            pack_id=pack_id[:40] if isinstance(pack_id, str) else None,
            output=output if isinstance(output, list) else None,
            payload=item,
            **fields,
        )

    return store_batch(db, Prediction, enrollment.patient_id, body.predictions, check_prediction, make_row)


@router.post(
    "/me/watch-chunks",
    status_code=status.HTTP_201_CREATED,
    response_model=WatchChunkSaved,
    responses={
        **PATIENT_ERRORS,
        403: {"description": "Not linked to a patient, monitoring ended, or not a Parkinson's patient"},
        422: {"description": "The data isn't a CLA1 chunk, or doesn't match its sha256 or sample count"},
    },
)
def upload_watch_chunk(
    body: WatchChunkUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Save one chunk of continuous wrist movement from the watch (about ten
    minutes). Only for patients monitored for Parkinson's. The same client_id
    sent again answers with the first chunk's id."""
    if "parkinsons" not in enrollment.patient.conditions:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "Watch data is only for Parkinson's patients."
        )

    try:
        data = base64.b64decode(body.data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "data isn't base64.") from None
    # The sha256 is of the gzip bytes, so a chunk damaged on the way is refused before
    # anything is unpacked. Then the chunk must read as CLA1 and hold the samples it says.
    if sha256_hex(data) != body.sha256:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The chunk doesn't match its sha256.")
    try:
        chunk = decode_chunk(data)
    except BadChunk:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The chunk isn't a CLA1 chunk.") from None
    if chunk["samples"] != body.samples:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The chunk doesn't match its sample count.")

    def earlier():
        return db.scalar(
            select(WatchChunk).where(
                WatchChunk.patient_id == enrollment.patient_id, WatchChunk.client_id == body.client_id
            )
        )

    saved = earlier()
    if saved is None:
        # The engine's copy first (app/chunk_copies.py): if it fails, nothing is stored and the
        # phone sends the chunk again later, so a chunk is never in the database without its copy.
        copies = chunk_copies()
        if copies is not None:
            try:
                copies.put(enrollment.patient_id, data, body.worn_minutes)
            except Exception:
                logger.exception("couldn't copy a watch chunk for the engine")
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "The chunk couldn't be stored. Send it again later."
                ) from None
        saved = WatchChunk(
            patient_id=enrollment.patient_id,
            client_id=body.client_id,
            start=body.start,
            end=body.end,
            start_ms=body.start_ms,
            rate_hz=body.rate_hz,
            units=body.units,
            counts_per_g=body.counts_per_g,
            samples=body.samples,
            wrist=body.wrist,
            worn_minutes=body.worn_minutes,
            format=body.format,
            sha256=body.sha256,
            data=data,
            mean_magnitude_g=chunk["mean_magnitude_g"],
        )
        db.add(saved)
        # The chunk is committed before its hours are worked out, so it is kept even if
        # that step fails. Its hours are then worked out again by the next chunk near it
        # (update_hours_near reaches WRIST_NONWEAR_MINUTES back) or scripts/compute_wrist_hours.py.
        try:
            db.commit()
        except IntegrityError:
            # The same chunk arrived twice at once; the other call stored it and works out its hours
            db.rollback()
            saved = earlier()
        else:
            # Work out again the hours this chunk adds to, with it
            end_ms = chunk["start_ms"] + chunk["samples"] * 1000 / chunk["rate_hz"]
            update_hours_near(db, enrollment.patient_id, chunk["start_ms"], end_ms)
            # Hours the engine already scored without this chunk are scored again at the next slot
            reopen_hours(db, enrollment.patient_id, chunk["start_ms"], end_ms)
            db.commit()

    return WatchChunkSaved(id=saved.id, client_id=saved.client_id)


WRIST_HOURS_PER_CALL = 24


@router.get("/me/wrist-hours", response_model=WristHourList, responses=PATIENT_ERRORS)
def get_wrist_hours(
    since: datetime | None = Query(
        default=None, description="Every finished hour starting at or after this time, oldest first, at most 24"
    ),
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """Finished clock hours of wrist movement, worked out on the server from the
    watch chunks, for the phone's model. Without since, only the last finished
    hour. A chunk that arrives late can still change an hour: computed_at says
    when it was worked out."""
    # Finished means the clock hour has ended. Its last chunks may still be on their
    # way, so the phone can ask for an hour again and compare computed_at.
    finished = select(WristHour).where(
        WristHour.patient_id == enrollment.patient_id,
        WristHour.hour_start <= utc_now() - timedelta(hours=1),
    )
    if since is None:
        rows = db.scalars(finished.order_by(WristHour.hour_start.desc()).limit(1))
    else:
        rows = db.scalars(
            finished.where(WristHour.hour_start >= as_utc(since))
            .order_by(WristHour.hour_start)
            .limit(WRIST_HOURS_PER_CALL)
        )
    return WristHourList(hours=[wrist_hour_view(row) for row in rows])


# ---------- The model the phone runs ----------


@router.get("/me/models", response_model=PhoneModelList, responses=PATIENT_ERRORS)
def get_models(enrollment: Enrollment = Depends(current_enrollment), db: Session = Depends(get_db)):
    """The model this patient's phone should run, with its file's sha256 and
    test cases the phone checks before using it. Empty when there is none."""
    entry = model_entry(assigned_model(db, enrollment))
    return PhoneModelList(models=[entry] if entry else [])


@router.get(
    "/me/models/{model_id}/file",
    response_class=Response,
    responses={
        **PATIENT_ERRORS,
        200: {"content": {"application/octet-stream": {}}, "description": "The .tflite file"},
        404: {"description": "Not a model for this patient"},
    },
)
def get_model_file(
    model_id: str,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """The model file, with its sha256 in the X-Model-SHA256 header. The
    current model, the one before it, and the pack's active model can be downloaded."""
    # A model this patient may not have answers 404, the same as one whose file is missing.
    # The header's sha256 is worked out from the bytes sent, so the phone can check the
    # download against it and against the sha256 GET /v1/me/models gave.
    allowed = downloadable_model_ids(db, enrollment)
    path = model_file(db.get(ModelVersion, model_id)) if model_id in allowed else None
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such model for this patient.")
    data = path.read_bytes()
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"X-Model-SHA256": sha256_hex(data)},
    )


@router.post("/me/models/status", status_code=status.HTTP_204_NO_CONTENT, responses=PATIENT_ERRORS)
def post_model_status(
    body: ModelStatusUpload,
    enrollment: Enrollment = Depends(current_enrollment),
    db: Session = Depends(get_db),
):
    """What the phone did with a model: started using it, refused it (wrong
    sha256, failed test cases), or went back to the one before."""
    # Only logged, for /dev, the care portal's model pages and the nightly status_<status>
    # metrics. A report never changes which model the patient is assigned.
    db.add(ModelStatus(patient_id=enrollment.patient_id, **body.model_dump()))
    db.commit()
