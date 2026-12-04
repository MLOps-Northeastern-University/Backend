import uuid
from datetime import UTC, date, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Date,
    DateTime,
    Float,
    ForeignKey,
    LargeBinary,
    String,
    UniqueConstraint,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


# Room for the app's longest client id: "dose:" + version + medicine uuid + date + time
CLIENT_ID_LENGTH = 128


def utc_now():
    """The time now, in UTC. The columns below take the function itself as their
    default, so each row gets the moment it was made, not when this module loaded."""
    return datetime.now(UTC)


def as_utc(moment: datetime | None) -> datetime | None:
    """Make sure a time from the database carries the UTC time zone."""
    if moment is not None and moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment


class Patient(Base):
    """Who the patient is. Health information, never used for login."""

    __tablename__ = "patients"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    full_name: Mapped[str] = mapped_column(String(200))
    phone: Mapped[str] = mapped_column(String(30))
    # What the patient may change from the app (PATCH /v1/me/profile), with the phone
    preferred_name: Mapped[str | None] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(200))
    profile_version: Mapped[int] = mapped_column(default=1)
    # Age when enrolled, and sex. Both are model inputs, so they are required.
    age: Mapped[int] = mapped_column()
    sex: Mapped[str] = mapped_column(String(10))
    # Like ["parkinsons"]. Each names a pack in packs/ (app/packs.py), which sets the
    # check-in questions, safety rules and phone model family; the watch data and
    # server scoring are for parkinsons only.
    conditions: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    # Parkinson's only, set by the care team; model inputs for the models that need them
    # (the inference engine, sent by app/scoring/engine_scores.py). The side Parkinson's affects more, left or right: the watch goes on
    # that wrist, and the model reads every wrist as a left one. Whether they have deep brain
    # stimulation. Empty for other conditions, or until set.
    affected_side: Mapped[str | None] = mapped_column(String(5))
    dbs: Mapped[bool | None] = mapped_column()

    # Firebase ID of the staff member who created this patient (empty for test scripts)
    created_by: Mapped[str | None] = mapped_column(String(128))

    # Archived by the care team (POST /v1/staff/patients/{id}/archive): out of the lists, the
    # notifications, the inbox and the appointment queue, every record kept, and restorable. Only
    # an archived patient can be deleted for good (doctors only).
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Firebase ID of the staff member who archived them, or "auto" when the nightly job did
    # (ARCHIVE_AFTER_DAYS after monitoring ended)
    archived_by: Mapped[str | None] = mapped_column(String(128))
    # When they were last restored: the nightly job doesn't archive them again for the same ending
    restored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    enrollment: Mapped["Enrollment"] = relationship(back_populates="patient")


class Enrollment(Base):
    """How the patient connects to MedNova. Login information only."""

    __tablename__ = "enrollments"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), unique=True)

    # pending: waiting for the patient to enter the code
    # active:  linked to a Firebase account
    # ended:   monitoring finished or sharing stopped
    status: Mapped[str] = mapped_column(String(20), default="pending")

    # One-time code from the discharge sheet, stored only in scrambled form
    code_hash: Mapped[str | None] = mapped_column(String(64), unique=True)
    code_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # The patient's Firebase account (Google, email, or any other sign-in)
    firebase_uid: Mapped[str | None] = mapped_column(String(128), unique=True)
    enrolled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # The phone's address for push notifications (Firebase Cloud Messaging)
    push_token: Mapped[str | None] = mapped_column(String(4096))
    push_token_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    monitoring_days: Mapped[int] = mapped_column(default=30)

    # When and why monitoring ended (the patient stopped sharing, or the care team ended it)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_reason: Mapped[str | None] = mapped_column(String(40))
    # The care team's own words when they end it (POST /v1/staff/patients/{id}/end-monitoring).
    # May be clinical, so it stays here and never goes in the audit log.
    end_note: Mapped[str | None] = mapped_column(String(500))
    # When the patient's monitoring data was deleted, after DATA_RETENTION_DAYS (scripts/end_and_purge.py)
    purged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # [{"doctor": ..., "hospital": ..., "clinic_phone": ..., "hours": ...}], shown on the app's Care tab
    care_team: Mapped[list[dict] | None] = mapped_column(JSON)
    # How the watch records, Parkinson's only: {"rate_hz": 100, "chunk_minutes": 10, ...}.
    # Empty means the app's defaults.
    watch_settings: Mapped[dict | None] = mapped_column(JSON)
    # How often the server scores this patient's hours, in minutes (1 to 60): the hour so far is
    # scored again at this pace, as a provisional score, until the hour ends and gets its final
    # one. Empty means SCORING_PACE_MINUTES. Live mode in the care portal sets 1.
    scoring_pace_minutes: Mapped[int | None] = mapped_column()

    # Which phone model this patient gets (app/phone_models.py). None means the
    # pack's default, "" means none. The previous one can still be downloaded,
    # so a phone mid-rollout or rolling back isn't stuck.
    model_id: Mapped[str | None] = mapped_column(String(100))
    previous_model_id: Mapped[str | None] = mapped_column(String(100))

    # The patient's own alert thresholds (app/flags.py), as in ClinicSetting.default_alert_thresholds.
    # Empty means the clinic's defaults, which follow any change an admin makes to them.
    alert_thresholds: Mapped[dict | None] = mapped_column(JSON)
    # Who last changed the care plan (watch wrist or thresholds) in the care portal, and when
    care_plan_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    care_plan_updated_by: Mapped[str | None] = mapped_column(String(200))

    patient: Mapped[Patient] = relationship(back_populates="enrollment")


class Recording(Base):
    """One movement task recorded by the watch, e.g. finger to nose.

    The raw accelerometer samples are kept in one JSON column: a 15-second
    task at 50 Hz is 750 samples, small enough for one row.
    """

    __tablename__ = "recordings"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    device: Mapped[str] = mapped_column(String(30))
    wrist: Mapped[str] = mapped_column(String(10))
    side: Mapped[str] = mapped_column(String(20))
    task: Mapped[str] = mapped_column(String(60))
    task_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    task_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    sampling_rate_hz: Mapped[int] = mapped_column()

    # [{"t": 1760900000.0, "x": 0.12, "y": -9.71, "z": 1.03}, ...]
    samples: Mapped[list[dict]] = mapped_column(JSON)

    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class QuestionnaireResponse(Base):
    """One set of answers to a condition pack's check-in questions."""

    __tablename__ = "responses"
    # One row per phone item. The app resends from its outbox until it hears back, and the
    # routers look for an earlier copy by client_id first; this constraint is the backstop
    # for a resend that races the first copy, which then can't be stored twice. Readings,
    # doses, predictions, watch chunks and requests have the same pair. Rows without a
    # client_id never clash (PostgreSQL treats each NULL as different).
    __table_args__ = (UniqueConstraint("patient_id", "client_id"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    # The phone's own id for this item, so a repeated send is stored only once
    client_id: Mapped[str | None] = mapped_column(String(CLIENT_ID_LENGTH))

    # Which pack the questions came from, so answers stay readable if the pack changes
    condition: Mapped[str] = mapped_column(String(40))
    pack_version: Mapped[int] = mapped_column()

    # {"kinesia": "Good", "fall": "No", ...}, keyed by the question ids in the pack
    answers: Mapped[dict] = mapped_column(JSON)
    # daily, care_team_request or patient: what made the patient answer
    trigger: Mapped[str | None] = mapped_column(String(30))

    answered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # The clock hour the answers describe (UTC, on the hour), for packs that ask
    # about one hour, to match it with that hour's prediction and wrist features.
    # Empty for questions about the whole day.
    period_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Prescription(Base):
    """One medicine on a patient's prescription. A new prescription ends the
    current rows (ended_at) and adds new ones, so the history is kept."""

    __tablename__ = "prescriptions"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    name: Mapped[str] = mapped_column(String(200))
    dose: Mapped[str] = mapped_column(String(100))
    # Times of day to take it, in the patient's local time: ["08:00", "20:00"]
    times: Mapped[list[str]] = mapped_column(JSON)

    # Firebase ID of the staff member who prescribed it
    prescribed_by: Mapped[str] = mapped_column(String(128))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DoseEvent(Base):
    """One dose the patient logged: taken, or skipped. Name and dose come from the
    prescription row, so the patient only reports which medicine and when. A dose
    the patient didn't log (missed) isn't here."""

    __tablename__ = "dose_events"
    __table_args__ = (UniqueConstraint("patient_id", "client_id"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    # The phone's own id for this dose, like "dose:4:<medicine id>:2026-11-14:08:00"
    client_id: Mapped[str | None] = mapped_column(String(CLIENT_ID_LENGTH))
    medicine_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("prescriptions.id"), index=True)

    # "taken" or "skipped". Only taken doses reach the model, the timeline and adherence.
    status: Mapped[str] = mapped_column(String(10), default="taken", server_default="taken")
    # When the patient took it, as they said (they may log it later); empty when skipped
    taken_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When it was due, from the phone's schedule; empty for an extra dose
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


# ---------- Sent to the phone (care team side) ----------


class Appointment(Base):
    """A visit or video call, shown on the app's Care tab. The app sees the id as "apt_<n>"."""

    __tablename__ = "appointments"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    type: Mapped[str] = mapped_column(String(20))  # in_person or video
    with_whom: Mapped[str | None] = mapped_column(String(200))
    location: Mapped[str | None] = mapped_column(String(300))
    video_url: Mapped[str | None] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="confirmed")  # confirmed or cancelled


class Message(Base):
    """One message in the patient's thread: from the care team (a note, a nudge, an
    update) or from the patient (a reply in the app). The app sees the id as
    "msg_<n>" and asks for the ones after the newest it has."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    # nudge, review, request_update, appointment, lab_result, checkin_request, or patient
    type: Mapped[str] = mapped_column(String(30))
    # care_team or patient
    sender: Mapped[str] = mapped_column(String(10), default="care_team", server_default="care_team")
    # client_id is only indexed, not a unique pair as on the phone's other items:
    # POST /v1/me/messages looks for an earlier copy itself, and care team messages have none.
    # The app's id for a patient's message, so sending it again saves it once
    client_id: Mapped[str | None] = mapped_column(String(128), index=True)
    title: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(String(2000))
    # None, or {"open": "checkin"} to make the app ask for a check-in
    action: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class LabResult(Base):
    """One lab test result, with the report as a PDF if there is one. The app sees the id as "lab_<n>"."""

    __tablename__ = "labs"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    test_name: Mapped[str] = mapped_column(String(200))
    value: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(40))
    reference_range: Mapped[str | None] = mapped_column(String(100))
    flag: Mapped[str] = mapped_column(String(10), default="normal")  # low, normal or high
    collected_on: Mapped[date] = mapped_column(Date)
    note: Mapped[str | None] = mapped_column(String(1000))
    file: Mapped[bytes | None] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


# ---------- Sent by the phone ----------


class PatientRequest(Base):
    """The patient asks for an appointment or a call back. The app sees the id as "req_<n>"."""

    __tablename__ = "patient_requests"
    __table_args__ = (UniqueConstraint("patient_id", "client_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    client_id: Mapped[str] = mapped_column(String(CLIENT_ID_LENGTH))

    type: Mapped[str] = mapped_column(String(30))  # appointment, urgent_appointment or call_back
    reason: Mapped[str] = mapped_column(String(500))
    preferred_times: Mapped[list[str]] = mapped_column(JSON, default=list)

    # open, scheduled, called_back or closed. The care team sets the note and appointment.
    status: Mapped[str] = mapped_column(String(20), default="open")
    note: Mapped[str | None] = mapped_column(String(500))
    appointment_id: Mapped[int | None] = mapped_column(ForeignKey("appointments.id"))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ProfileChange(Base):
    """What the patient changed in their profile from the app, for the care team to see."""

    __tablename__ = "profile_changes"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    changes: Mapped[dict] = mapped_column(JSON)  # {"phone": "(617) 555-0199"}
    version: Mapped[int] = mapped_column()
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Reading(Base):
    """One health reading from Health Connect or typed in: steps, heart rate,
    sleep, glucose, blood pressure, weight and so on. Point readings have a
    time; readings over a period (steps, heart rate, sleep) have a start and end.
    The whole item is kept in payload, since each metric has its own fields."""

    __tablename__ = "readings"
    __table_args__ = (UniqueConstraint("patient_id", "client_id"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    client_id: Mapped[str | None] = mapped_column(String(CLIENT_ID_LENGTH))

    metric: Mapped[str] = mapped_column(String(40))
    time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict] = mapped_column(JSON)

    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Prediction(Base):
    """One result of the model, with what it was given: from the phone, or from
    the server running the same model again to check the phone."""

    __tablename__ = "predictions"
    __table_args__ = (UniqueConstraint("patient_id", "client_id"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    client_id: Mapped[str | None] = mapped_column(String(CLIENT_ID_LENGTH))

    model_id: Mapped[str] = mapped_column(String(100))
    pack_id: Mapped[str | None] = mapped_column(String(40))
    made_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The hour the model scored, to match it with that hour's check-in and wrist
    # features. Empty when the phone doesn't send it.
    hour_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # phone, or server for the server's own run of the same model
    source: Mapped[str] = mapped_column(String(10), default="phone")
    # The phone's model gives a list ([off_risk]). The server's scores (the inference engine's) are
    # a dict instead ({"worn", "probs", "p_off", "p_asleep", "p_any_tremor"}, app/scoring/engine_scores.py):
    # JSON holds either, and model_metrics.off_risk reads both.
    output: Mapped[list | None] = mapped_column(JSON)
    # False for the server's score of an hour that hadn't ended (plus its grace minutes) when it was
    # scored: the hour so far, replaced in place as the hour goes on and then by the final score.
    # The nightly metrics and the drift check count final scores only. The phone's are always final.
    final: Mapped[bool] = mapped_column(default=True, server_default=true())
    # The item as sent. A phone's may carry the model's inputs, latency_ms and nudged, which
    # the nightly metrics (drift, latency) and /dev read; the server's names the release
    # and the kinds of input it used.
    payload: Mapped[dict] = mapped_column(JSON)

    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class WatchChunk(Base):
    """Ten minutes or so of continuous wrist movement from the watch, as the
    app packs it (CLA1 + gzip, int16 counts). The bytes stay in the database
    for now; moving them to Cloud Storage only changes where data is kept."""

    __tablename__ = "watch_chunks"
    __table_args__ = (UniqueConstraint("patient_id", "client_id"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    # "watch:<start_ms>:<rate>:<samples>", the same for the same chunk
    client_id: Mapped[str] = mapped_column(String(CLIENT_ID_LENGTH))

    # start and end as times, for range queries (the nightly chunk delay) and display;
    # start_ms to the millisecond, which the wrist hour maths works from
    start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    start_ms: Mapped[int] = mapped_column(BigInteger)
    rate_hz: Mapped[int] = mapped_column()
    units: Mapped[str] = mapped_column(String(10))
    counts_per_g: Mapped[int] = mapped_column()
    samples: Mapped[int] = mapped_column()
    wrist: Mapped[str] = mapped_column(String(20))
    # The watch's own count of worn minutes in the chunk. The server's scoring takes it as
    # the worn flag (the inference engine reads it from the chunk's name), as the watch has no temperature sensor;
    # wrist_hours judges wear from long still stretches instead.
    worn_minutes: Mapped[int] = mapped_column()
    format: Mapped[str] = mapped_column(String(20))
    sha256: Mapped[str] = mapped_column(String(64))
    data: Mapped[bytes] = mapped_column(LargeBinary)
    # Average size of the movement in g, worked out on arrival (about 1 when still)
    mean_magnitude_g: Mapped[float | None] = mapped_column(Float)

    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ModelStatus(Base):
    """What the phone did with a model: active, failed its test cases, rolled back, and so on."""

    __tablename__ = "model_statuses"
    # No client_id: every report is a new row, kept as a log of what the phone did.
    # The nightly metrics count them by status as status_<status>.

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    model_id: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(30))
    reason: Mapped[str | None] = mapped_column(String(500))
    previous_model_id: Mapped[str | None] = mapped_column(String(100))
    app_version: Mapped[str | None] = mapped_column(String(30))
    at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


# ---------- Model and monitoring ----------


class WristHour(Base):
    """One clock hour of one patient's wrist movement: the model's 7 inputs,
    worked out from all of that hour's watch chunks with MLModel's feature maths
    (app/wrist_features.py). The same unit and features as the COPS training
    table. Worked out again each time a chunk for the hour arrives."""

    __tablename__ = "wrist_hours"
    # One row per patient and hour, replaced in place (app/wrist_hours.py update_hours).
    # Read by the hourly score-hours job (which hours have data, and these features), the
    # portal's wear time, GET /v1/me/wrist-hours for the phone, and the nightly metrics.
    __table_args__ = (UniqueConstraint("patient_id", "hour_start"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    hour_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # As the watch settings name it, like most_affected
    wrist: Mapped[str] = mapped_column(String(20))

    chunk_count: Mapped[int] = mapped_column()
    # Seconds of 100 Hz samples in the hour, and how many of them were not in a
    # long still stretch (the watch off the wrist, see wrist_nonwear_minutes)
    valid_seconds: Mapped[int] = mapped_column()
    worn_seconds: Mapped[int] = mapped_column()
    # Worn for at least half of valid_seconds. Empty with no samples to judge
    worn: Mapped[bool | None] = mapped_column()
    # Breaks between samples over 0.05 s, and samples past 8 g (MLModel's n_gaps, n_clipped)
    n_gaps: Mapped[int] = mapped_column()
    n_clipped: Mapped[int] = mapped_column()
    # ok, insufficient_data (under 60 s of samples) or unsupported_rate (no 100 Hz chunks)
    status: Mapped[str] = mapped_column(String(20))

    # The model's inputs. Empty unless status is ok
    move_mean: Mapped[float | None] = mapped_column(Float)
    move_std: Mapped[float | None] = mapped_column(Float)
    move_p95: Mapped[float | None] = mapped_column(Float)
    still_fraction: Mapped[float | None] = mapped_column(Float)
    tremor_mean: Mapped[float | None] = mapped_column(Float)
    tremor_p95: Mapped[float | None] = mapped_column(Float)
    tremor_ratio: Mapped[float | None] = mapped_column(Float)
    feature_spec_version: Mapped[int] = mapped_column()

    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ModelVersion(Base):
    """One model the phones can run, and how far it is rolled out. Training runs
    and offline accuracy stay in MLflow; this is what the API needs to serve it."""

    __tablename__ = "model_versions"
    # The phones' .tflite models only. The server's own scoring model isn't here: the
    # inference engine serves the version the MLModel registry's active.json names
    # (app/scoring/release.py reads which), so it is released and rolled back there.
    __table_args__ = (UniqueConstraint("family", "version"),)

    # Like "parkinsons-risk-demo-v2". Predictions and model statuses use the same id.
    model_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    # The versions of one model, named by the condition pack ("model": "parkinsons-risk")
    family: Mapped[str] = mapped_column(String(60))
    version: Mapped[int] = mapped_column()
    pack_id: Mapped[str] = mapped_column(String(40))

    # Which feature recipe the inputs need (the app's HourFeatures, MLModel's features.py)
    feature_spec_version: Mapped[int] = mapped_column()
    min_app_version: Mapped[str | None] = mapped_column(String(30))
    # ["move_mean", ...], {"name": "off_risk", "nudge_above": 0.8}, and inputs with
    # known answers that the phone checks before using the model
    inputs: Mapped[list[str]] = mapped_column(JSON)
    output: Mapped[dict] = mapped_column(JSON)
    test_cases: Mapped[list[dict]] = mapped_column(JSON)
    # What the training data's inputs looked like, one wrist, for drift checks:
    # {"rows": 236, "features": {"move_mean": {"mean", "std", "edges", "shares"}}}.
    # Exported with the model (models/<model_id>.stats.json). Empty without one
    training_stats: Mapped[dict | None] = mapped_column(JSON)

    # The file in the models folder for now, a Cloud Storage path later
    tflite_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)

    # candidate: registered, no phone gets it
    # canary:    rollout_percent of the family's patients get it
    # active:    everyone else gets it
    # retired:   no phone gets it any more
    status: Mapped[str] = mapped_column(String(20), default="candidate")
    rollout_percent: Mapped[int] = mapped_column(default=0)

    # The registered model's version in MLflow, where its training run is
    mlflow_model_version: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    # Firebase ID of the staff member who changed the rollout
    rolled_out_by: Mapped[str | None] = mapped_column(String(128))
    rolled_out_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelMetric(Base):
    """One number about the model in use for one night (a UTC day), overall or
    for one group of patients, written by scripts/compute_model_metrics.py. It
    holds no patient IDs, so it can stay after patient data is deleted."""

    __tablename__ = "model_metrics"
    # No unique constraint: app/model_metrics.py compute_night and app/scoring/drift.py
    # check_night each delete what they are about to write for the night, then add it again.

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    night: Mapped[date] = mapped_column(Date, index=True)
    # Empty for numbers about the data rather than one model, like worn_hour_share
    model_id: Mapped[str | None] = mapped_column(String(100))
    # Like off_recall, nudge_rate or psi_move_mean
    name: Mapped[str] = mapped_column(String(60))
    # all, or a group like sex=female or age_group=65+. Groups under 5 patients aren't written
    slice: Mapped[str] = mapped_column(String(100), default="all")
    value: Mapped[float | None] = mapped_column(Float)
    # How many rows the value comes from (predictions, hour pairs, wrist hours, ...)
    count: Mapped[int] = mapped_column()
    # More about the value, like the confusion matrix and the cut-off
    details: Mapped[dict | None] = mapped_column(JSON)

    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Alert(Base):
    """Something the care team must act on, open until someone reviews it. For
    now a pack's safety rule set off by a check-in, like FALL_REPORTED."""

    __tablename__ = "alerts"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    # safety_rule for now; later a risk tier that rose, or watch data that stopped
    kind: Mapped[str] = mapped_column(String(30))
    # The pack rule that fired, like FALL_REPORTED
    rule_id: Mapped[str | None] = mapped_column(String(60))
    reason: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    # open or reviewed, with the Firebase ID of the staff member who reviewed it
    status: Mapped[str] = mapped_column(String(20), default="open")
    reviewed_by: Mapped[str | None] = mapped_column(String(128))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class SystemAlert(Base):
    """Something wrong with the service, not with a patient, for the admin area's Monitoring page:
    a Cloud Monitoring incident (its alert policies, MLModel infra/monitoring.tf), a CI or pipeline
    alert, or the nightly drift check. One row per incident, kept open until it closes. It holds no
    patient data (app/system_alerts.py)."""

    __tablename__ = "system_alerts"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    # Where it came from, so a repeat updates the same row: monitoring:<incident id>, ci:<key>,
    # drift:<model id>
    key: Mapped[str] = mapped_column(String(200), unique=True)
    # monitoring, ci or drift
    source: Mapped[str] = mapped_column(String(20), index=True)
    # The alert policy's name, like "A Backend job failed", or what CI or the drift check said
    title: Mapped[str] = mapped_column(String(200))
    detail: Mapped[str | None] = mapped_column(String(1000))
    # critical, warning or info
    severity: Mapped[str] = mapped_column(String(20), default="warning")
    # open or closed
    state: Mapped[str] = mapped_column(String(20), default="open", index=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The incident, logs or workflow run to look at
    url: Mapped[str | None] = mapped_column(String(1000))
    # An admin saw it: who and when (the row stays open until its source closes it)
    acknowledged_by: Mapped[str | None] = mapped_column(String(100))
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class StaffThreadRead(Base):
    """When the care team last read a patient's conversation in the care portal,
    so the inbox can count what the patient sent since. One row per patient:
    the care team shares one inbox."""

    __tablename__ = "staff_thread_reads"

    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), primary_key=True)
    read_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    read_by: Mapped[str | None] = mapped_column(String(128))


# ---------- Care portal: staff, audit and clinic settings ----------


class StaffAccount(Base):
    """A care portal account. Firebase signs people in; this row says what they may do. A row is
    made when an admin invites someone, or the first time a staff member signs in. Its role and
    disabled flag win over the role in the Firebase token, so a change takes effect at once."""

    __tablename__ = "staff"

    uid: Mapped[str] = mapped_column(String(128), primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    display_name: Mapped[str] = mapped_column(String(100))
    # nurse, doctor or admin; empty for no access
    role: Mapped[str | None] = mapped_column(String(20))
    disabled: Mapped[bool] = mapped_column(default=False)
    # True once an admin invited or changed the account: from then on its role here is the one that
    # counts. Until then the role follows the Firebase token (scripts/set_staff_role.py).
    managed: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_sign_in_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AuditEntry(Base):
    """Who did what, for the admin's audit log. IDs and field names only: never a patient's name,
    clinical values, message text or a question to the assistant."""

    __tablename__ = "audit_log"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    actor_uid: Mapped[str] = mapped_column(String(128))
    actor_email: Mapped[str] = mapped_column(String(254))
    actor_name: Mapped[str] = mapped_column(String(100))
    # Like patient.viewed or model.rollout (app/audit.py lists them)
    action: Mapped[str] = mapped_column(String(40), index=True)
    # No foreign key: the entry outlives a deleted patient
    patient_id: Mapped[uuid.UUID | None] = mapped_column(index=True)
    detail: Mapped[str | None] = mapped_column(String(300))


class ClinicSetting(Base):
    """The clinic's settings, one row (id 1). Missing until an admin first saves them; until then
    app/clinic.py's defaults apply."""

    __tablename__ = "clinic_settings"

    id: Mapped[int] = mapped_column(primary_key=True)
    clinic_name: Mapped[str] = mapped_column(String(100))
    default_monitoring_days: Mapped[int] = mapped_column()
    # {"off_hours_increase": 1, "dyskinesia_hours": 2, "missed_dose_share": 0.2, "low_wear_share": 0.6}
    default_alert_thresholds: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_by: Mapped[str] = mapped_column(String(100))


# ---------- Care portal: visits and notes ----------


class Visit(Base):
    """One clinic or video visit: started by anyone on the care team, saved as it is filled in, and
    signed by a doctor, which locks it. Signed visits are kept: never edited or deleted. The
    rest tremor score at a known time is the label the watch's estimate is compared with."""

    __tablename__ = "visits"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)

    visited_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    setting: Mapped[str] = mapped_column(String(10))  # clinic or video
    medication_state: Mapped[str | None] = mapped_column(String(5))  # on or off
    last_dose_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # MDS-UPDRS: totals and scores only, never the scale's item wording
    updrs_part3_total: Mapped[int | None] = mapped_column()
    rest_tremor_score: Mapped[int | None] = mapped_column()
    dyskinesia_during_exam: Mapped[str | None] = mapped_column(String(12))
    off_hours_per_day: Mapped[float | None] = mapped_column(Float)
    dyskinesia_hours_per_day: Mapped[float | None] = mapped_column(Float)
    hoehn_yahr: Mapped[float | None] = mapped_column(Float)
    falls_since_last_visit: Mapped[int | None] = mapped_column()
    freezing_of_gait: Mapped[bool | None] = mapped_column()
    # {"systolic": 128, "diastolic": 80}
    bp_lying: Mapped[dict | None] = mapped_column(JSON)
    bp_standing: Mapped[dict | None] = mapped_column(JSON)
    # {"mood": "no_concern", "psychosis": "not_asked", ...}
    screening: Mapped[dict] = mapped_column(JSON)
    moca_score: Mapped[int | None] = mapped_column()
    exercise_advised: Mapped[bool] = mapped_column(default=False)
    referrals: Mapped[list[str]] = mapped_column(JSON, default=list)
    plan: Mapped[str] = mapped_column(String(2000), default="")
    next_visit_on: Mapped[date | None] = mapped_column(Date, index=True)
    note: Mapped[str] = mapped_column(String(5000), default="")

    # in_progress or signed
    status: Mapped[str] = mapped_column(String(20), default="in_progress")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    started_by: Mapped[str] = mapped_column(String(128))
    started_by_name: Mapped[str] = mapped_column(String(100))
    signed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    signed_by: Mapped[str | None] = mapped_column(String(128))
    signed_by_name: Mapped[str | None] = mapped_column(String(100))


class ClinicianNote(Base):
    """A phone call or general note about a patient. A draft is its author's own until signed;
    a signed note is kept, and changes come as addenda."""

    __tablename__ = "clinician_notes"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id"), index=True)
    kind: Mapped[str] = mapped_column(String(10))  # phone or general
    body: Mapped[str] = mapped_column(String(5000))
    author_uid: Mapped[str] = mapped_column(String(128))
    author_name: Mapped[str] = mapped_column(String(100))
    author_role: Mapped[str] = mapped_column(String(10))  # nurse or doctor
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    signed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class NoteAddendum(Base):
    """Something added to a signed note."""

    __tablename__ = "note_addenda"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    note_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("clinician_notes.id"), index=True)
    body: Mapped[str] = mapped_column(String(2000))
    author_uid: Mapped[str] = mapped_column(String(128))
    author_name: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
