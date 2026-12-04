from datetime import date, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

# The diseases MedNova supports. Each one has a file in the packs folder.
Condition = Literal["heart_failure", "type_2_diabetes", "hypertension", "parkinsons"]

Sex = Literal["female", "male", "other"]

# Parkinson's: the side it affects more (the watch's wrist)
Side = Literal["left", "right"]

# A time of day, 24-hour clock: "08:00", "20:30"
TimeOfDay = Annotated[str, Field(pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")]

# The phone's own id for an item it uploads. Sending the same one again is safe:
# the item is stored once.
ClientId = Annotated[str, Field(min_length=1, max_length=128, examples=["7f1c2e9a-5b0d-4c1e-9a61-3c3f7f2d8b10"])]


# ---------- Medicines (used by both sides) ----------

class Medicine(BaseModel):
    """One medicine on a prescription, as the care team enters it."""

    name: str = Field(min_length=1, max_length=200, examples=["Levodopa/Carbidopa"])
    dose: str = Field(min_length=1, max_length=100, examples=["100/25 mg"])
    times: list[TimeOfDay] = Field(
        min_length=1, max_length=12, examples=[["08:00", "12:00", "16:00", "20:00"]]
    )

    @field_validator("times")
    @classmethod
    def sort_times(cls, times: list[str]) -> list[str]:
        """Earliest first, without repeats."""
        return sorted(set(times))


class MedicineOut(Medicine):
    """A medicine as the API returns it. The id is what the phone sends back
    when the patient takes a dose."""

    id: UUID


class PrescribedMedicine(MedicineOut):
    """A medicine in the patient's care plan, with who prescribed it and when."""

    prescribed_by: str | None = Field(examples=["Dr. Priya Raman"])
    updated_at: datetime | None


# ---------- Patient app ----------

class EnrollRequest(BaseModel):
    """POST /v1/enroll: the one-time code from the discharge sheet. Case, spaces and
    dashes don't matter (app/security.py normalize_code), so K7QM-3XPA and k7qm 3xpa
    are the same code."""

    code: str = Field(min_length=8, max_length=12, examples=["K7QM-3XPA"])


class EnrollResponse(BaseModel):
    patient_name: str
    conditions: list[str]
    monitoring_days: int


class PushTokenRequest(BaseModel):
    push_token: str = Field(min_length=10, max_length=4096)


class CarePlanResponse(BaseModel):
    """GET /v1/me/care-plan. packs are the condition pack files as they are (packs/*.json),
    so a pack change, once deployed, reaches the phones at their next sync with no new
    app release, as long as it only uses question types the app knows."""

    patient_name: str
    conditions: list[str]
    monitoring_days: int
    enrolled_at: datetime | None
    packs: list[dict]
    care_team: list[dict] = []
    prescriptions: list[PrescribedMedicine] = []
    appointments: list[dict] = []
    # The app reads lab results from GET /v1/me/labs
    lab_results: list[dict] = []
    # {"checkin_time": null, "sync_interval_minutes": 60, "watch": {...}}. checkin_time
    # null means the pack's own time. watch is only there for Parkinson's patients.
    settings: dict = {}


class Sample(BaseModel):
    """One accelerometer reading: time in Unix seconds, and x, y, z in m/s²."""

    t: float
    x: float
    y: float
    z: float


class RecordingUpload(BaseModel):
    """One movement task from the watch. There is no patient_id: the API
    takes the patient from the sign-in, so a phone can't upload for someone else."""

    device: str = Field(min_length=1, max_length=30, examples=["watch"])
    wrist: Literal["left", "right"]
    side: Literal["most_affected", "least_affected"]
    task: str = Field(pattern=r"^[a-z0-9_]{1,60}$", examples=["finger_to_nose_left"])
    # Unix seconds, like 1760900000. Pydantic turns them into dates.
    task_start: datetime = Field(examples=[1760900000])
    task_end: datetime = Field(examples=[1760900015])
    sampling_rate_hz: int = Field(ge=1, le=1000, examples=[50])
    # At most 20 minutes at 50 Hz
    samples: list[Sample] = Field(
        min_length=1,
        max_length=60_000,
        examples=[[
            {"t": 1760900000.00, "x": 0.12, "y": -9.71, "z": 1.03},
            {"t": 1760900000.02, "x": 0.15, "y": -9.68, "z": 1.10},
        ]],
    )

    @model_validator(mode="after")
    def end_after_start(self):
        """A task must last some time: an end equal to its start is refused too."""
        if self.task_end <= self.task_start:
            raise ValueError("task_end must be after task_start")
        return self


class RecordingSaved(BaseModel):
    id: UUID
    sample_count: int


class ResponseUpload(BaseModel):
    """Answers to one condition's check-in questions. Question ids and answer
    types come from the condition pack, and the API checks them against it."""

    condition: Condition = Field(examples=["parkinsons"])
    client_id: ClientId | None = None
    answered_at: datetime = Field(examples=["2026-11-14T15:20:00Z"])
    # For a pack that asks about one hour: the UTC hour the answers describe
    # (14:00 for 14:00 to 15:00), exactly on the hour
    period_start: datetime | None = Field(default=None, examples=["2026-11-14T14:00:00Z"])
    # daily, care_team_request or patient: what made the patient answer
    trigger: str | None = Field(default=None, max_length=30, examples=["daily"])
    answers: dict = Field(
        min_length=1,
        examples=[{"kinesia": "Slight akinesia (a little stiff or slow)", "tremor": "None", "fall": "No"}],
    )


class ResponseSaved(BaseModel):
    id: UUID
    condition: str
    pack_version: int


class Dose(BaseModel):
    """One dose the patient logged. Which medicine, by its id from the care plan.
    Sent again with the same client_id, it replaces the first: a corrected time,
    taken after all, or with status "undone", removed."""

    medicine_id: UUID
    client_id: ClientId | None = None
    status: Literal["taken", "skipped", "undone"] = "taken"
    # When they took it, as the patient says: they may log it later than they took it
    taken_at: datetime | None = Field(default=None, examples=[1760900000])
    # When it was due; empty for an extra dose
    scheduled_for: datetime | None = None

    @model_validator(mode="after")
    def needs_what_it_says(self):
        """A taken dose needs its time, an undone one the client_id of the dose to
        remove, and only a taken dose keeps a taken_at."""
        if self.status == "taken" and self.taken_at is None:
            raise ValueError("A taken dose needs taken_at.")
        if self.status == "undone" and not self.client_id:
            raise ValueError("Undoing a dose needs the client_id it was sent with.")
        if self.status != "taken":
            self.taken_at = None
        return self


class DoseUpload(BaseModel):
    """The app sends the doses taken since its last sync, in one batch."""

    doses: list[Dose] = Field(min_length=1, max_length=200)


class DosesSaved(BaseModel):
    saved: int


class MessageOut(BaseModel):
    id: str = Field(examples=["msg_121"])
    type: Literal["nudge", "review", "request_update", "appointment", "lab_result", "checkin_request", "patient"]
    # Who wrote it: the care team, or the patient (their own replies, so the app shows the whole conversation)
    sender: Literal["care_team", "patient"] = "care_team"
    # The patient's messages only: the id the app sent it with
    client_id: str | None = None
    created_at: datetime
    title: str
    body: str
    action: dict | None = Field(examples=[None, {"open": "checkin"}])


class MessageList(BaseModel):
    """has_more is only ever true when the app asked with after: it should then ask
    again from the newest id it got."""

    messages: list[MessageOut]
    has_more: bool


class PatientMessageCreate(BaseModel):
    """The patient writes to the care team from the app."""

    model_config = {"extra": "forbid"}

    client_id: ClientId
    body: str = Field(min_length=1, max_length=1000, examples=["My hands shake more in the evening. Is that normal?"])

    @field_validator("body")
    @classmethod
    def not_blank(cls, body: str) -> str:
        """A body of only spaces is refused, and the body is stored trimmed."""
        if not body.strip():
            raise ValueError("body can't be blank")
        return body.strip()


class LabOut(BaseModel):
    """One lab result in GET /v1/me/labs. The PDF isn't in the list: has_file says
    whether GET /v1/me/labs/{id}/file has one."""

    id: str = Field(examples=["lab_14"])
    test_name: str
    value: float | None
    unit: str | None
    reference_range: str | None
    flag: Literal["low", "normal", "high"]
    collected_on: date
    note: str | None
    has_file: bool


class LabList(BaseModel):
    labs: list[LabOut]


RequestType = Literal["appointment", "urgent_appointment", "call_back"]
RequestStatus = Literal["open", "scheduled", "called_back", "closed"]


class RequestCreate(BaseModel):
    """The patient asks the care team for an appointment or a call back."""

    client_id: ClientId
    type: RequestType
    reason: str = Field(min_length=1, max_length=500, examples=["I feel dizzy after my morning dose"])
    preferred_times: list[datetime] = Field(default=[], max_length=3)

    @field_validator("reason")
    @classmethod
    def not_blank(cls, reason: str) -> str:
        if not reason.strip():
            raise ValueError("reason can't be blank")
        return reason.strip()


class RequestCreated(BaseModel):
    request_id: str = Field(examples=["req_88"])
    status: RequestStatus
    created_at: datetime


class RequestOut(RequestCreated):
    """One request in GET /v1/me/requests, with what the care team did about it: the
    status, their note, and the appointment once one is booked (scheduled)."""

    type: RequestType
    updated_at: datetime | None
    appointment_id: str | None = Field(examples=["apt_32"])
    note: str | None


class RequestList(BaseModel):
    requests: list[RequestOut]


class ProfileUpdate(BaseModel):
    """What the patient may change from the app. Send only the fields that change."""

    model_config = {"extra": "forbid"}

    phone: str | None = Field(default=None, min_length=7, max_length=30, pattern=r"^[0-9+\-(). ]+$")
    preferred_name: str | None = Field(default=None, max_length=120)
    email: str | None = Field(default=None, max_length=200)


class ProfileOut(BaseModel):
    """first_name is the first word of full_name, which only the care team can change.
    preferred_name is the patient's own."""

    first_name: str
    preferred_name: str | None
    phone: str | None
    email: str | None


class ProfileResponse(BaseModel):
    patient: ProfileOut
    version: int


class StopSharingRequest(BaseModel):
    """POST /v1/me/stop-sharing. The body may be left out; reason is kept as the
    enrollment's end_reason."""

    reason: str = Field(default="patient_choice", max_length=40)


class ReadingUpload(BaseModel):
    """Health readings since the last sync. Each item is checked on its own
    (see POST /v1/me/readings), so one bad item doesn't stop the others."""

    readings: list[dict] = Field(max_length=500)


class PredictionUpload(BaseModel):
    """The phone model's results since the last sync. Each item is checked on its own
    (see POST /v1/me/predictions) and stored whole as the prediction's payload, so a new
    field from the app needs no change here."""

    predictions: list[dict] = Field(max_length=500)


class Rejected(BaseModel):
    """One item that wasn't stored: its place in the batch, its client_id if it had one,
    and why (UNKNOWN_METRIC, MISSING_FIELD, BAD_NUMBER, BAD_ITEM, BAD_CLIENT_ID or
    NOT_ON_THE_HOUR). The same item sent again gets the same code."""

    index: int
    client_id: str | None
    code: str = Field(examples=["UNKNOWN_METRIC"])


class UploadResult(BaseModel):
    """How many items were stored (or were already stored), and why the others weren't."""

    accepted: int
    rejected: list[Rejected]


class WatchChunkUpload(BaseModel):
    """About ten minutes of continuous wrist movement from the watch. data is
    the chunk as the app packs it (CLA1 + gzip), in base64."""

    client_id: ClientId = Field(examples=["watch:1761379200000:100:60000"])
    start: datetime
    end: datetime
    # start_ms, rate_hz, counts_per_g and samples repeat the chunk's own header. The API
    # checks samples against it; the row stores the values sent here.
    start_ms: int
    rate_hz: int = Field(ge=1, le=1000)
    units: str = Field(default="g", max_length=10)
    counts_per_g: int = Field(ge=1)
    samples: int = Field(ge=1)
    wrist: str = Field(max_length=20, examples=["most_affected"])
    worn_minutes: int = Field(ge=0)
    format: Literal["CLA1+gzip"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    # 8,000,000 base64 characters is about 6 MB of gzip, far above a ten-minute chunk.
    # app/watch.py separately caps what the chunk may unpack to.
    data: str = Field(max_length=8_000_000)


class WatchChunkSaved(BaseModel):
    id: UUID
    client_id: str


class WristHourOut(BaseModel):
    """One clock hour of wrist movement, worked out on the server from the
    hour's watch chunks: the phone model's inputs for that hour."""

    hour_start: datetime
    wrist: str = Field(examples=["most_affected"])
    # ok, insufficient_data (under 60 s of samples) or unsupported_rate (no 100 Hz chunks)
    status: Literal["ok", "insufficient_data", "unsupported_rate"]
    # Worn for at least half of valid_seconds. Empty with no samples to judge
    worn: bool | None
    valid_seconds: int
    worn_seconds: int
    chunk_count: int
    feature_spec_version: int = Field(examples=[3])
    # The model's inputs by name, like {"move_mean": 0.0052, ...}. Empty unless status is ok
    features: dict[str, float | None] | None
    # When the hour was last worked out: a chunk that arrives late changes it
    computed_at: datetime


class WristHourList(BaseModel):
    hours: list[WristHourOut]


# ---------- Care portal ----------

class CreatePatientRequest(BaseModel):
    """POST /v1/staff/patients from the care portal, and the /dev page's form: a new
    patient, for whom the API makes a one-time code for the discharge sheet."""

    full_name: str = Field(min_length=1, max_length=200, examples=["Bahadur Washington"])
    phone: str = Field(
        min_length=7,
        max_length=30,
        pattern=r"^[0-9+\-() ]+$",
        examples=["+1 555 0100"],
    )
    age: int = Field(ge=0, le=120, examples=[67])
    sex: Sex
    conditions: list[Condition] = Field(min_length=1, max_length=3, examples=[["heart_failure"]])
    monitoring_days: int = Field(default=30, ge=1, le=90)
    # Parkinson's: the side it affects more, and deep brain stimulation. Optional here, and can be
    # set later (PATCH /v1/staff/patients/{id}); a model that needs them can't score the patient
    # until they are.
    affected_side: Side | None = None
    dbs: bool | None = None

    @field_validator("conditions")
    @classmethod
    def remove_repeats(cls, conditions: list[str]) -> list[str]:
        """Each condition once, in the order given. The order matters: the phone model
        comes from the first pack whose family has one (app/phone_models.py)."""
        return list(dict.fromkeys(conditions))


class PatientUpdate(BaseModel):
    """What the care team can change after creating a patient, with the same rules as creating one:
    corrections to the name or phone, the length of monitoring, and for Parkinson's the side it
    affects more and DBS. Fields left out stay as they are. A field this doesn't know is an error,
    not ignored, so a change the Backend can't make is never reported as saved."""

    model_config = {"extra": "forbid"}

    # Corrections. Left out to keep them; they can't be emptied (null is a 422), so None is only
    # the "not sent" default.
    full_name: str = Field(default=None, min_length=1, max_length=200)
    phone: str = Field(default=None, min_length=7, max_length=30, pattern=r"^[0-9+\-() ]+$")
    # How long monitoring lasts: not once it has ended (409), and not shorter than the days
    # already monitored (422).
    monitoring_days: int = Field(default=None, ge=1, le=90)
    # Parkinson's, often known only later: null clears them.
    affected_side: Side | None = None
    dbs: bool | None = None

    @field_validator("full_name", "phone", "monitoring_days")
    @classmethod
    def not_null(cls, value):
        # These can be left out, but not cleared
        if value is None:
            raise ValueError("can't be empty")
        return value


class CreatePatientResponse(BaseModel):
    """one_time_code is only ever in this response: the database keeps a keyed hash of
    it, so it can't be read back later. The portal shows or prints it straight away."""

    patient_id: UUID
    one_time_code: str
    code_expires_at: datetime
    conditions: list[str]
    monitoring_days: int


EnrollmentStatus = Literal["pending", "active", "ended"]


class PatientFlagOut(BaseModel):
    """The patient's most important flag right now (app/flags.py). The portal picks the words."""

    kind: str
    value: float | None = None


class PatientSummary(BaseModel):
    """One row in the dashboard's patient list."""

    id: UUID
    full_name: str
    conditions: list[str]
    status: EnrollmentStatus
    code_expired: bool
    created_at: datetime
    enrolled_at: datetime | None
    age: int | None = None
    sex: Sex | None = None
    # None when the patient isn't being monitored (pending or ended)
    flag: PatientFlagOut | None = None
    # Set when the care team archived them (only listed with archived=true)
    archived_at: datetime | None = None


FlagGroup = Literal["needs_review", "data_issue"]


class PatientSearch(BaseModel):
    """POST /v1/staff/patients/search: the list's filters in the body, so names stay out of URLs and logs."""

    search: str | None = Field(default=None, max_length=100)
    status: EnrollmentStatus | None = None
    flag_group: FlagGroup | None = None
    # True: only archived patients; false (the default): only the others
    archived: bool = False
    limit: int = Field(default=50, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class PatientList(BaseModel):
    total: int
    patients: list[PatientSummary]


class PatientDetail(BaseModel):
    """Everything the dashboard shows on one patient's page."""

    id: UUID
    full_name: str
    phone: str
    age: int
    sex: Sex
    conditions: list[str]
    created_at: datetime
    created_by: str | None
    affected_side: Side | None = None
    dbs: bool | None = None

    status: EnrollmentStatus
    code_expired: bool
    code_expires_at: datetime | None
    enrolled_at: datetime | None
    monitoring_days: int
    monitoring_ends_at: datetime | None
    push_notifications_on: bool
    prescription: list[MedicineOut]
    # Set when the care team archived them
    archived_at: datetime | None = None


class PrescriptionUpdate(BaseModel):
    """The patient's full list of medicines from now on. It replaces the
    current list; an empty list stops all medicines."""

    medicines: list[Medicine] = Field(max_length=20)


class PhoneModelList(BaseModel):
    """The models the phone should have, one per pack that has one."""

    models: list[dict]


class ModelStatusUpload(BaseModel):
    """POST /v1/me/models/status: what the phone did with a model. status is free text
    (active, failed, rolled_back, ...) and stored as sent; at is when it happened, on
    the phone's clock. It decides which night's metrics count it (without it, the
    time it arrived does)."""

    model_id: str = Field(min_length=1, max_length=100)
    status: str = Field(min_length=1, max_length=30, examples=["active"])
    reason: str | None = Field(default=None, max_length=500)
    previous_model_id: str | None = Field(default=None, max_length=100)
    app_version: str | None = Field(default=None, max_length=30)
    at: datetime | None = None
