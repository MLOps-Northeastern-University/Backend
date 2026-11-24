"""The /dev page: what the phone sent, and forms to send things back to it.

Laptop only. It has no sign-in, so app/main.py includes it only when
DEV_TOOLS is on. The phone picks up anything sent from here at its next sync
(when the app opens, on Sync now, and every hour).
"""
import email.parser
import email.policy
import json
from datetime import UTC, date, datetime, timedelta
from html import escape
from urllib.parse import parse_qs, urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.push import notify
from app.db import get_db
from app.enrollment import create_patient_with_code
from app.medicines import current_medicines, replace_prescription
from app.models import (
    Alert,
    Appointment,
    DoseEvent,
    Enrollment,
    LabResult,
    Message,
    ModelMetric,
    ModelStatus,
    ModelVersion,
    Patient,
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
from app.patient_data import (
    DEFAULT_WATCH_SETTINGS,
    add_message,
    appointment_view,
    care_plan_settings,
    end_monitoring,
    parse_public_id,
    public_id,
)
from app.phone_models import assigned_model, model_file
from app.schemas import CreatePatientRequest, Medicine

router = APIRouter(prefix="/dev", tags=["Dev tools"], include_in_schema=False)

# The one-time codes of patients made here, while the API runs. The database
# keeps only a scrambled copy, so this is the only place to read them back.
codes: dict[UUID, str] = {}

# How many of the newest rows each From the phone table shows, and the choices the
# forms offer. The message types are the care team's; a patient's own messages come
# from the app as type patient.
ROWS = 20
MESSAGE_TYPES = ["review", "nudge", "checkin_request", "appointment", "lab_result", "request_update"]
REQUEST_STATUSES = ["scheduled", "called_back", "closed", "open"]
CONDITIONS = ["parkinsons", "heart_failure", "type_2_diabetes", "hypertension"]


# ---------- Reading forms without python-multipart ----------


async def read_form(request: Request) -> dict:
    """The fields of a posted form, as {name: text}, or bytes for a file.

    Starlette's own form reader needs python-multipart; these forms are small
    enough to read with the standard library instead.
    """
    body = await request.body()
    content_type = request.headers.get("content-type", "")

    if content_type.startswith("multipart/form-data"):
        # Multipart form data is MIME, so the email parser can read it once the
        # Content-Type header, with its boundary, is put in front of the body
        message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
        )
        fields = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            payload = part.get_payload(decode=True) or b""
            if part.get_filename() is not None:
                fields[name] = payload or None
            else:
                fields[name] = payload.decode("utf-8").strip()
        return fields

    # A field sent more than once (the conditions checkboxes) comes back as a list
    parsed = parse_qs(body.decode("utf-8"), keep_blank_values=True)
    return {name: values[-1].strip() if len(values) == 1 else values for name, values in parsed.items()}


def text(form: dict, name: str) -> str | None:
    """A form field as text, or None when it is missing, empty, a list or a file."""
    value = form.get(name)
    return value or None if isinstance(value, str) else None


def local_time(value: str | None) -> datetime | None:
    """A datetime-local field (the laptop's own time) as a UTC time."""
    if not value:
        return None
    return datetime.fromisoformat(value).astimezone().astimezone(UTC)


def back(patient_id=None, note: str | None = None) -> RedirectResponse:
    """Back to the page after a form, with the patient still chosen and a note to show
    once. 303, so the browser loads the page with GET and a reload never posts the form
    again."""
    query = {}
    if patient_id:
        query["p"] = str(patient_id)
    if note:
        query["note"] = note
    return RedirectResponse("/dev" + ("?" + urlencode(query) if query else ""), status_code=303)


def find_patient(db: Session, form: dict) -> Patient:
    """The patient the form's hidden patient_id names, or 404."""
    try:
        patient = db.get(Patient, UUID(text(form, "patient_id") or ""))
    except ValueError:
        patient = None
    if patient is None:
        raise HTTPException(404, "No patient with this ID. Create one first.")
    return patient


# ---------- To the phone ----------


@router.post("/patients")
async def create_patient(request: Request, db: Session = Depends(get_db)):
    """Make a patient and their one-time code, as the care portal does at discharge.
    The code is kept in codes, so the Patients table can show it until it is used."""
    form = await read_form(request)
    conditions = form.get("conditions") or []
    if isinstance(conditions, str):
        conditions = [conditions]
    # Through the portal's own request shape, so the form is held to the same rules
    try:
        body = CreatePatientRequest(
            full_name=text(form, "full_name") or "",
            phone=text(form, "phone") or "",
            age=int(text(form, "age") or 0),
            sex=text(form, "sex") or "other",
            conditions=conditions,
            monitoring_days=int(text(form, "monitoring_days") or 30),
        )
    except (ValidationError, ValueError) as error:
        return back(note=f"Not created: {error}".splitlines()[0])

    patient, code = create_patient_with_code(
        db,
        full_name=body.full_name,
        phone=body.phone,
        age=body.age,
        sex=body.sex,
        conditions=body.conditions,
        monitoring_days=body.monitoring_days,
        created_by="dev",
    )
    codes[patient.id] = code
    return back(patient.id, f"Created {patient.full_name}. Code: {code}")


@router.post("/care-team")
async def set_care_team(request: Request, db: Session = Depends(get_db)):
    form = await read_form(request)
    patient = find_patient(db, form)
    patient.enrollment.care_team = [
        {
            "doctor": text(form, "doctor"),
            "hospital": text(form, "hospital"),
            "clinic_phone": text(form, "clinic_phone"),
            "hours": text(form, "hours"),
        }
    ]
    db.commit()
    # Here and in the other forms that change what the phone shows: after the commit, a
    # push wakes the phone when PUSH_ENABLED is on and it has a token; otherwise the
    # phone sees the change at its next sync
    notify(db, patient.id, "care_plan_changed")
    return back(patient.id, "Care team saved.")


@router.post("/appointments")
async def add_appointment(request: Request, db: Session = Depends(get_db)):
    form = await read_form(request)
    patient = find_patient(db, form)
    start = local_time(text(form, "start"))
    if start is None:
        return back(patient.id, "Not added: choose a start time.")
    is_video = text(form, "type") == "video"
    db.add(
        Appointment(
            patient_id=patient.id,
            start=start,
            end=start + timedelta(minutes=int(text(form, "minutes") or 30)),
            type="video" if is_video else "in_person",
            with_whom=text(form, "with"),
            location=None if is_video else text(form, "location"),
            video_url=text(form, "video_url") if is_video else None,
            status="confirmed",
        )
    )
    db.commit()
    notify(db, patient.id, "care_plan_changed")
    return back(patient.id, "Appointment added.")


@router.post("/appointments/cancel")
async def cancel_appointment(request: Request, db: Session = Depends(get_db)):
    form = await read_form(request)
    patient = find_patient(db, form)
    appointment = db.get(Appointment, parse_public_id("apt", text(form, "appointment_id")) or 0)
    if appointment is not None and appointment.patient_id == patient.id:
        appointment.status = "cancelled"
        db.commit()
    notify(db, patient.id, "care_plan_changed")
    return back(patient.id, "Appointment cancelled.")


@router.post("/messages")
async def send_message(request: Request, db: Session = Depends(get_db)):
    """A care team message. A checkin_request, or the box ticked, adds the action
    {"open": "checkin"}, which makes the app open a check-in."""
    form = await read_form(request)
    patient = find_patient(db, form)
    kind = text(form, "type") if text(form, "type") in MESSAGE_TYPES else "review"
    ask_checkin = kind == "checkin_request" or text(form, "open_checkin") == "on"
    add_message(
        db,
        patient.id,
        kind,
        text(form, "title") or "A message from your care team",
        text(form, "body") or "",
        {"open": "checkin"} if ask_checkin else None,
    )
    db.commit()
    notify(db, patient.id, "new_message")
    return back(patient.id, "Message sent. The phone is woken if it has a push token; else tap Sync now.")


@router.post("/labs")
async def add_lab(request: Request, db: Session = Depends(get_db)):
    form = await read_form(request)
    patient = find_patient(db, form)
    file = form.get("file") if isinstance(form.get("file"), bytes) else None
    # A PDF starts with %PDF. Anything else is refused, since the phone is served the
    # file as application/pdf (GET /v1/me/labs/{id}/file).
    if file is not None and not file.startswith(b"%PDF"):
        return back(patient.id, "Not added: the file isn't a PDF.")
    value = text(form, "value")
    db.add(
        LabResult(
            patient_id=patient.id,
            test_name=text(form, "test_name") or "Lab test",
            value=float(value) if value else None,
            unit=text(form, "unit"),
            reference_range=text(form, "reference_range"),
            flag=text(form, "flag") if text(form, "flag") in ("low", "normal", "high") else "normal",
            collected_on=date.fromisoformat(text(form, "collected_on") or date.today().isoformat()),
            note=text(form, "note"),
            file=file,
        )
    )
    db.commit()
    notify(db, patient.id, "lab_added")
    return back(patient.id, "Lab result added.")


def parse_medicines(lines: str) -> list[Medicine]:
    """One medicine per line: name | dose | 08:00 12:00 20:00"""
    medicines = []
    for line in lines.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3:
            raise ValueError(f"Write each line as name | dose | times: {line}")
        name, dose, times = parts
        medicines.append(Medicine(name=name, dose=dose, times=times.replace(",", " ").split()))
    return medicines


@router.post("/prescription")
async def change_prescription(request: Request, db: Session = Depends(get_db)):
    form = await read_form(request)
    patient = find_patient(db, form)
    try:
        medicines = parse_medicines(text(form, "medicines") or "")
    except (ValidationError, ValueError) as error:
        return back(patient.id, f"Not changed: {error}".splitlines()[0])
    # The care team's doctor stands in as the prescriber. replace_prescription ends the old
    # rows and gives every medicine a new id; doses already logged keep naming the old ones.
    team = patient.enrollment.care_team or [{}]
    replace_prescription(db, patient.id, medicines, prescribed_by=team[0].get("doctor") or "dev")
    notify(db, patient.id, "care_plan_changed")
    return back(patient.id, "Prescription changed. Every medicine has a new id.")


@router.post("/requests/answer")
async def answer_request(request: Request, db: Session = Depends(get_db)):
    """Answer a patient's request as the care team would: set its status and note,
    book a 30-minute visit when it is scheduled, and send a request_update message."""
    form = await read_form(request)
    patient = find_patient(db, form)
    row = db.get(PatientRequest, parse_public_id("req", text(form, "request_id")) or 0)
    if row is None or row.patient_id != patient.id:
        return back(patient.id, "No such request for this patient.")

    new_status = text(form, "status") if text(form, "status") in REQUEST_STATUSES else "closed"
    row.status = new_status
    row.note = text(form, "note")
    row.updated_at = utc_now()

    start = local_time(text(form, "appointment_start"))
    if new_status == "scheduled" and start is not None:
        appointment = Appointment(
            patient_id=patient.id,
            start=start,
            end=start + timedelta(minutes=30),
            type="in_person",
            with_whom=(patient.enrollment.care_team or [{}])[0].get("doctor"),
            location=text(form, "location"),
            status="confirmed",
        )
        db.add(appointment)
        db.flush()
        row.appointment_id = appointment.id

    titles = {
        "scheduled": "Your appointment is booked",
        "called_back": "Your care team called you back",
        "closed": "Your request was closed",
        "open": "Your request is still open",
    }
    add_message(
        db,
        patient.id,
        "request_update",
        titles[new_status],
        row.note or ("See Care for the time and place." if new_status == "scheduled" else ""),
    )
    db.commit()
    notify(db, patient.id, "new_message")
    return back(patient.id, f"Request {public_id('req', row.id)} answered.")


@router.post("/watch-settings")
async def set_watch_settings(request: Request, db: Session = Depends(get_db)):
    form = await read_form(request)
    patient = find_patient(db, form)
    # The whole object is replaced, a blank field taking the default. The app reads it
    # from the care plan's settings.watch, which only Parkinson's patients get.
    patient.enrollment.watch_settings = {
        "rate_hz": int(text(form, "rate_hz") or DEFAULT_WATCH_SETTINGS["rate_hz"]),
        "chunk_minutes": int(text(form, "chunk_minutes") or DEFAULT_WATCH_SETTINGS["chunk_minutes"]),
        "from": text(form, "from") or DEFAULT_WATCH_SETTINGS["from"],
        "to": text(form, "to") or DEFAULT_WATCH_SETTINGS["to"],
        "wrist": text(form, "wrist") or DEFAULT_WATCH_SETTINGS["wrist"],
    }
    db.commit()
    notify(db, patient.id, "care_plan_changed")
    return back(patient.id, "Watch settings saved.")


@router.post("/model")
async def choose_model(request: Request, db: Session = Depends(get_db)):
    """A rollout or rollback: the phone downloads and checks the new model at its next sync."""
    form = await read_form(request)
    patient = find_patient(db, form)
    enrollment = patient.enrollment
    chosen = text(form, "model_id") or ""
    if chosen and db.get(ModelVersion, chosen) is None:
        return back(patient.id, "No such model.")
    current = assigned_model(db, enrollment)
    current_id = current.model_id if current else None
    # The one being left becomes previous_model_id, which the phone may still download
    # to go back. The choice overrides the rollout for this patient from then on: none
    # is stored as "", and nothing here puts the patient back on the rollout.
    if chosen != (current_id or ""):
        enrollment.previous_model_id = current_id
        enrollment.model_id = chosen
        db.commit()
    return back(patient.id, f"Model set to {chosen or 'none'}.")


@router.post("/end")
async def end(request: Request, db: Session = Depends(get_db)):
    """End monitoring as the care team would. Unlike the portal's end-monitoring, no
    enrollment_ended push is sent, so the phone finds out at its next call (403)."""
    form = await read_form(request)
    patient = find_patient(db, form)
    if patient.enrollment.status == "ended":
        return back(patient.id, "Already ended.")
    end_monitoring(patient.enrollment, "care_team")
    db.commit()
    return back(patient.id, "Monitoring ended. The app deletes its data at its next call.")


# ---------- The page ----------


def when(moment: datetime | None) -> str:
    """A time on the laptop's clock, short."""
    if moment is None:
        return ""
    return as_utc(moment).astimezone().strftime("%b %d %H:%M:%S")


def ago(moment: datetime | None) -> str:
    """How long ago, short: seconds, then minutes, then the time itself from 90 minutes on."""
    if moment is None:
        return "nothing yet"
    seconds = int((datetime.now(UTC) - as_utc(moment)).total_seconds())
    if seconds < 90:
        return f"{seconds}s ago"
    if seconds < 5400:
        return f"{seconds // 60} min ago"
    return when(moment)


def table(title: str, headers: list[str], rows: list[list], empty: str = "Nothing yet.") -> str:
    """One titled HTML table. The cells go in as HTML, so a link or a badge works, which
    means callers must escape anything that came from a phone or a form (with e)."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    if not rows:
        body = f'<tr><td colspan="{len(headers)}" class="muted">{escape(empty)}</td></tr>'
    else:
        body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<section><h3>{escape(title)} <span class="count">{len(rows)}</span></h3><table><tr>{head}</tr>{body}</table></section>'


def e(value) -> str:
    return escape("" if value is None else str(value))


def plain_json(value, limit: int = 160) -> str:
    raw = json.dumps(value, separators=(", ", ": "), default=str)
    return raw if len(raw) <= limit else raw[: limit - 1] + "…"


def short_json(value, limit: int = 160) -> str:
    return e(plain_json(value, limit))


def newest_received(db: Session, patient_id: UUID) -> datetime | None:
    """When the patient's phone last sent anything, over every kind of upload, for the
    Patients table. Requests have no received_at, so their created_at stands in."""
    times = [
        db.scalar(select(func.max(model.received_at)).where(model.patient_id == patient_id))
        for model in (Reading, QuestionnaireResponse, DoseEvent, Prediction, WatchChunk, ProfileChange, Recording)
    ]
    times.append(db.scalar(select(func.max(PatientRequest.created_at)).where(PatientRequest.patient_id == patient_id)))
    times = [as_utc(t) for t in times if t is not None]
    return max(times) if times else None


def newest(db: Session, model, patient_id: UUID, order=None):
    order = order if order is not None else model.received_at
    return db.scalars(select(model).where(model.patient_id == patient_id).order_by(order.desc()).limit(ROWS)).all()


def patient_options(patients: list[Patient], selected: Patient | None) -> str:
    return "".join(
        f'<option value="{p.id}"{" selected" if selected and p.id == selected.id else ""}>{e(p.full_name)}</option>'
        for p in patients
    )


@router.get("", response_class=HTMLResponse)
def page(p: str | None = None, note: str | None = None, db: Session = Depends(get_db)):
    """The whole page, built anew on every load (with refresh on, every 3 s). The
    patient in ?p= is shown, else the newest active one, else the newest of all."""
    patients = db.scalars(select(Patient).join(Patient.enrollment).order_by(Patient.created_at.desc())).all()

    selected = None
    if p:
        try:
            selected = db.get(Patient, UUID(p))
        except ValueError:
            selected = None
    if selected is None and patients:
        active = [x for x in patients if x.enrollment.status == "active"]
        selected = (active or patients)[0]

    # Top: every patient
    patient_rows = []
    for x in patients:
        enrollment: Enrollment = x.enrollment
        code = codes.get(x.id, "(made elsewhere)") if enrollment.status == "pending" else ""
        link = f'<a href="/dev?p={x.id}">{e(x.full_name)}</a>'
        if selected and x.id == selected.id:
            link = f"<b>▸ {link}</b>"
        patient_rows.append([
            link,
            e(", ".join(x.conditions)),
            f'<span class="status {e(enrollment.status)}">{e(enrollment.status)}</span>'
            + (f" ({e(enrollment.end_reason)})" if enrollment.end_reason else ""),
            f"<code>{e(code)}</code>" if code else "",
            "yes" if enrollment.push_token else "no",
            e(ago(newest_received(db, x.id))),
        ])
    top = table("Patients", ["Name", "Conditions", "Status", "One-time code", "Push token", "Newest from phone"],
                patient_rows, "No patients yet. Create one below.")

    from_phone = ""
    to_phone = ""
    if selected is not None:
        sid = selected.id
        medicine_names = {
            row.id: f"{row.name} {row.dose}"
            for row in db.scalars(select(Prescription).where(Prescription.patient_id == sid))
        }

        readings = []
        for r in newest(db, Reading, sid):
            item = r.payload
            if r.metric == "blood_pressure":
                value = f'{item.get("systolic")}/{item.get("diastolic")} {item.get("unit") or ""}'
            elif r.metric == "sleep_session":
                value = plain_json(item.get("stages_min"))
            elif r.metric == "heart_rate" and item.get("avg") is not None:
                value = f'avg {item.get("avg")} (min {item.get("min")}, max {item.get("max")}) {item.get("unit") or ""}'
            else:
                value = f'{item.get("value")} {item.get("unit") or ""}'
            moment = when(r.time) if r.time else f"{when(r.start)} to {when(r.end)}"
            readings.append([e(when(r.received_at)), e(r.metric), e(moment), e(value), e(item.get("entry") or "")])

        responses = [
            [e(when(r.received_at)), e(r.condition), short_json(r.answers), e(when(r.answered_at))]
            for r in newest(db, QuestionnaireResponse, sid)
        ]
        alerts = [
            [e(when(a.created_at)), e(a.kind), e(a.rule_id or ""), e(a.reason), e(a.status)]
            for a in newest(db, Alert, sid, Alert.created_at)
        ]
        doses = [
            [e(when(d.received_at)), e(medicine_names.get(d.medicine_id, d.medicine_id)),
             e(when(d.taken_at) if d.status == "taken" else d.status)]
            for d in newest(db, DoseEvent, sid)
        ]
        predictions = [
            [e(when(x.received_at)), e(x.model_id), short_json(x.output), e(when(x.made_at)),
             e("yes" if x.payload.get("nudged") else "")]
            for x in newest(db, Prediction, sid)
        ]
        chunks = [
            [e(when(c.received_at)), e(when(c.start)), e(f"{c.samples:,} @ {c.rate_hz} Hz"), e(c.worn_minutes),
             e(f"{len(c.data) / 1024:.0f}"),
             e(f"{c.mean_magnitude_g:.3f}" if c.mean_magnitude_g is not None else "")]
            for c in newest(db, WatchChunk, sid)
        ]
        chunk_count = db.scalar(select(func.count(WatchChunk.id)).where(WatchChunk.patient_id == sid))
        wrist_hours = [
            [e(when(h.hour_start)), e(h.chunk_count), e(h.valid_seconds), e(h.worn_seconds),
             e({True: "yes", False: "no"}.get(h.worn, "")), e(h.status)]
            + [e(f"{value:.4f}" if value is not None else "")
               for value in (h.move_mean, h.still_fraction, h.tremor_mean, h.tremor_ratio)]
            for h in newest(db, WristHour, sid, WristHour.hour_start)
        ]
        requests = [
            [e(when(r.created_at)), e(public_id("req", r.id)), e(r.type), e(r.reason), e(r.status), e(r.note or "")]
            for r in newest(db, PatientRequest, sid, PatientRequest.created_at)
        ]
        profile = [
            [e(when(c.received_at)), short_json(c.changes), e(c.version)]
            for c in newest(db, ProfileChange, sid)
        ]
        statuses = [
            [e(when(x.received_at)), e(x.model_id), e(x.status), e(x.reason or ""), e(x.previous_model_id or ""),
             e(x.app_version or "")]
            for x in newest(db, ModelStatus, sid)
        ]
        enrollment = selected.enrollment
        stopped = (
            [[e(when(enrollment.ended_at)), e(enrollment.end_reason)]] if enrollment.status == "ended" else []
        )

        from_phone = "".join([
            table("Readings", ["Received", "Metric", "Time", "Value", "Entry"], readings),
            table("Check-in responses", ["Received", "Condition", "Answers", "Answered"], responses),
            table("Alerts for the care team", ["Raised", "Kind", "Rule", "Reason", "Status"], alerts),
            table("Doses", ["Received", "Medicine", "Taken at"], doses),
            table("Predictions", ["Received", "Model", "Output", "Made at", "Nudged"], predictions),
            table(f"Watch chunks ({chunk_count} in all)",
                  ["Received", "Start", "Samples", "Worn min", "KB", "Mean |a| (g)"], chunks),
            table("Wrist hours (worked out from the chunks)",
                  ["Hour", "Chunks", "Valid s", "Worn s", "Worn", "Status", "Move mean", "Still", "Tremor mean",
                   "Tremor ratio"], wrist_hours),
            table("Requests", ["Received", "Id", "Type", "Reason", "Status", "Note"], requests),
            table("Profile changes", ["Received", "Changes", "Version"], profile),
            table("Model status", ["Received", "Model", "Status", "Reason", "Previous", "App"], statuses),
            table("Stop sharing", ["Ended", "Reason"], stopped, "Still sharing." if enrollment.status != "ended"
                  else ""),
        ])
        to_phone = to_phone_forms(db, selected)

    patient_note = f'<p class="note">{e(note)}</p>' if note else ""
    selected_title = (
        f'{e(selected.full_name)} <span class="status {e(selected.enrollment.status)}">'
        f"{e(selected.enrollment.status)}</span>" if selected else "No patient selected"
    )
    return HTMLResponse(PAGE.format(
        note=patient_note,
        top=top,
        create=CREATE_FORM.format(conditions="".join(
            f'<label class="inline"><input type="checkbox" name="conditions" value="{c}"'
            f'{" checked" if c == "parkinsons" else ""}> {c}</label>' for c in CONDITIONS
        )),
        selected=selected_title,
        from_phone=from_phone or '<p class="muted">Create a patient to see what their phone sends.</p>',
        to_phone=to_phone,
        metrics=model_metrics_table(db),
        now=e(when(utc_now())),
    ))


def model_metrics_table(db: Session) -> str:
    """The newest night of model_metrics, for every patient."""
    night = db.scalar(select(func.max(ModelMetric.night)))
    rows = [] if night is None else [
        [e(m.model_id or "(the data)"), e(m.name), e(m.slice),
         e(f"{m.value:.4g}" if m.value is not None else ""), e(m.count)]
        for m in db.scalars(
            select(ModelMetric).where(ModelMetric.night == night)
            .order_by(ModelMetric.model_id.nulls_first(), ModelMetric.name, ModelMetric.slice)
        )
    ]
    title = f"Model metrics for {night} (UTC)" if night else "Model metrics"
    return table(title, ["Model", "Metric", "Slice", "Value", "Count"], rows,
                 "None yet. Run python -m scripts.compute_model_metrics.")


def to_phone_forms(db: Session, patient: Patient) -> str:
    """The To the phone forms for one patient, each filled in with what is set now, or
    a sample value, and posting to the routes above with the patient's id hidden in it."""
    pid = patient.id
    hidden = f'<input type="hidden" name="patient_id" value="{pid}">'
    enrollment = patient.enrollment
    team = (enrollment.care_team or [{}])[0]
    watch = care_plan_settings(enrollment).get("watch")

    appointments = db.scalars(
        select(Appointment).where(Appointment.patient_id == pid).order_by(Appointment.start)
    ).all()
    appointment_rows = "".join(
        f"<li>{e(public_id('apt', a.id))}: {e(when(a.start))}, {e(appointment_view(a)['type'])}"
        f" with {e(a.with_whom)}, <b>{e(a.status)}</b>"
        + (f' <form method="post" action="/dev/appointments/cancel" class="inline">{hidden}'
           f'<input type="hidden" name="appointment_id" value="{public_id("apt", a.id)}">'
           f'<button class="small">cancel</button></form>' if a.status == "confirmed" else "")
        + "</li>"
        for a in appointments
    ) or '<li class="muted">None</li>'

    medicines = current_medicines(db, pid)
    medicine_lines = "\n".join(f"{m.name} | {m.dose} | {' '.join(m.times)}" for m in medicines) or (
        "Levodopa/Carbidopa | 100/25 mg | 08:00 12:00 16:00 20:00"
    )

    open_requests = db.scalars(
        select(PatientRequest).where(PatientRequest.patient_id == pid).order_by(PatientRequest.id.desc())
    ).all()
    request_options = "".join(
        f'<option value="{public_id("req", r.id)}">{public_id("req", r.id)} {e(r.type)} ({e(r.status)}):'
        f" {e(r.reason[:40])}</option>"
        for r in open_requests
    )

    labs = db.scalars(select(LabResult).where(LabResult.patient_id == pid).order_by(LabResult.id.desc())).all()
    lab_rows = "".join(
        f"<li>{e(public_id('lab', lab.id))}: {e(lab.test_name)} {e(lab.value)} {e(lab.unit)} ({e(lab.flag)})"
        f"{' + PDF' if lab.file else ''}</li>"
        for lab in labs
    ) or '<li class="muted">None</li>'

    messages = db.scalars(select(Message).where(Message.patient_id == pid).order_by(Message.id.desc()).limit(5)).all()
    message_rows = "".join(
        f"<li>{e(public_id('msg', m.id))} {e(when(m.created_at))} <b>{e(m.type)}</b>: {e(m.title or m.body)}</li>"
        for m in messages
    ) or '<li class="muted">None</li>'

    type_options = "".join(f'<option value="{t}">{t}</option>' for t in MESSAGE_TYPES)
    status_options = "".join(f'<option value="{s}">{s}</option>' for s in REQUEST_STATUSES)
    default_start = (datetime.now() + timedelta(days=3)).replace(hour=10, minute=30, second=0, microsecond=0)
    wrist_options = "".join(
        f'<option value="{w}"{" selected" if watch and watch["wrist"] == w else ""}>{w}</option>'
        for w in ("most_affected", "least_affected", "left", "right")
    )

    watch_form = (
        f"""<form method="post" action="/dev/watch-settings" class="card">{hidden}
        <h4>Watch settings</h4>
        <label>Rate (Hz) <input name="rate_hz" type="number" min="25" max="200" value="{watch['rate_hz']}"></label>
        <label>Chunk (min) <input name="chunk_minutes" type="number" min="1" max="60" value="{watch['chunk_minutes']}"></label>
        <label>From <input name="from" type="time" value="{e(watch['from'])}"></label>
        <label>To <input name="to" type="time" value="{e(watch['to'])}"></label>
        <label>Wrist <select name="wrist">{wrist_options}</select></label>
        <button>Save</button></form>"""
        if watch else '<div class="card"><h4>Watch settings</h4><p class="muted">Parkinson\'s patients only.</p></div>'
    )

    current = assigned_model(db, enrollment)
    current_model = current.model_id if current else None
    registered = db.scalars(select(ModelVersion).order_by(ModelVersion.family, ModelVersion.version)).all()
    model_options = '<option value="">none</option>' + "".join(
        f'<option value="{e(m.model_id)}"{" selected" if m.model_id == current_model else ""}>'
        f'{e(m.model_id)} ({e(m.status)}){"" if model_file(m) else " (file missing)"}</option>'
        for m in registered
    )
    if not registered:
        missing_note = " (no models registered: run python -m scripts.seed_models)"
    elif current and model_file(current) is None:
        missing_note = " (its file isn't in the models folder, so the phone gets none)"
    else:
        missing_note = ""

    return f"""
    <div class="grid">
      <form method="post" action="/dev/care-team" class="card">{hidden}
        <h4>Care team</h4>
        <label>Doctor <input name="doctor" value="{e(team.get('doctor') or 'Dr. Priya Raman')}"></label>
        <label>Hospital <input name="hospital" value="{e(team.get('hospital') or 'Charles River Medical Center')}"></label>
        <label>Clinic phone <input name="clinic_phone" value="{e(team.get('clinic_phone') or '(617) 555-0142')}"></label>
        <label>Hours <input name="hours" value="{e(team.get('hours') or '8 AM to 8 PM')}"></label>
        <button>Save</button>
      </form>

      <form method="post" action="/dev/appointments" class="card">{hidden}
        <h4>Add an appointment</h4>
        <label>Start <input name="start" type="datetime-local" value="{default_start:%Y-%m-%dT%H:%M}"></label>
        <label>Minutes <input name="minutes" type="number" value="30" min="5" max="240"></label>
        <label>Type <select name="type"><option value="in_person">in person</option><option value="video">video</option></select></label>
        <label>With <input name="with" value="{e(team.get('doctor') or 'Dr. Priya Raman')}"></label>
        <label>Location <input name="location" value="Charles River Medical Center, Clinic 4B"></label>
        <label>Video link <input name="video_url" value="https://meet.example.com/abc"></label>
        <button>Add</button>
        <ul>{appointment_rows}</ul>
      </form>

      <form method="post" action="/dev/messages" class="card">{hidden}
        <h4>Send a message</h4>
        <label>Type <select name="type">{type_options}</select></label>
        <label>Title <input name="title" value="Dr. Raman's team reviewed your readings"></label>
        <label>Body <textarea name="body" rows="2">Your numbers look steady. Keep taking your medicines.</textarea></label>
        <label class="inline"><input type="checkbox" name="open_checkin"> Ask for a check-in (action open: checkin)</label>
        <button>Send</button>
        <ul>{message_rows}</ul>
      </form>

      <form method="post" action="/dev/labs" class="card" enctype="multipart/form-data">{hidden}
        <h4>Add a lab result</h4>
        <label>Test <input name="test_name" value="Vitamin B12"></label>
        <label>Value <input name="value" value="310"></label>
        <label>Unit <input name="unit" value="pg/mL"></label>
        <label>Reference range <input name="reference_range" value="200 to 900"></label>
        <label>Flag <select name="flag"><option>normal</option><option>low</option><option>high</option></select></label>
        <label>Collected on <input name="collected_on" type="date" value="{date.today().isoformat()}"></label>
        <label>Note <input name="note" value="Checked because levodopa can lower it."></label>
        <label>PDF (optional) <input name="file" type="file" accept="application/pdf"></label>
        <button>Add</button>
        <ul>{lab_rows}</ul>
      </form>

      <form method="post" action="/dev/prescription" class="card">{hidden}
        <h4>Change the prescription</h4>
        <label>One per line: name | dose | times
          <textarea name="medicines" rows="4">{e(medicine_lines)}</textarea></label>
        <p class="muted">Replaces the whole list. An empty box stops all medicines.</p>
        <button>Replace</button>
      </form>

      <form method="post" action="/dev/requests/answer" class="card">{hidden}
        <h4>Answer a request</h4>
        <label>Request <select name="request_id">{request_options or '<option value="">No requests yet</option>'}</select></label>
        <label>Status <select name="status">{status_options}</select></label>
        <label>Note <input name="note" value="Booked by the clinic."></label>
        <label>Appointment (if scheduled) <input name="appointment_start" type="datetime-local" value="{default_start:%Y-%m-%dT%H:%M}"></label>
        <label>Location <input name="location" value="Charles River Medical Center, Clinic 4B"></label>
        <p class="muted">Also sends a request_update message.</p>
        <button>Answer</button>
      </form>

      {watch_form}

      <form method="post" action="/dev/model" class="card">{hidden}
        <h4>Phone model</h4>
        <label>Model <select name="model_id">{model_options}</select></label>
        <p class="muted">Now: {e(current_model or "none")}{e(missing_note)}. Changing it is a rollout or rollback;
        the phone checks the file's sha256 and test cases, then reports below.</p>
        <button>Set</button>
      </form>

      <form method="post" action="/dev/end" class="card danger" onsubmit="return confirm('End monitoring for this patient?')">{hidden}
        <h4>End monitoring</h4>
        <p class="muted">Same as Stop sharing in the app: every later call gets 403 and the app deletes its data.</p>
        <button>End monitoring</button>
      </form>
    </div>"""


# CREATE_FORM and PAGE are str.format templates, so the braces in their CSS and
# script are doubled to come out as single ones. What goes into them is HTML
# already: text from a phone or a form is escaped before it gets there.
CREATE_FORM = """
<form method="post" action="/dev/patients" class="card">
  <h4>Create a patient</h4>
  <label>Name <input name="full_name" value="Bahadur Washington" required></label>
  <div>{conditions}</div>
  <label>Phone <input name="phone" value="(617) 555-0100"></label>
  <label>Age <input name="age" type="number" value="67" min="0" max="120"></label>
  <label>Sex <select name="sex"><option>male</option><option>female</option><option>other</option></select></label>
  <label>Monitoring days <input name="monitoring_days" type="number" value="30" min="1" max="90"></label>
  <button>Create and show the code</button>
</form>"""

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MedNova dev</title>
<style>
  :root {{ color-scheme: light dark; --line: #8884; --muted: #888; --accent: #2563eb; }}
  body {{ font: 14px/1.4 system-ui, sans-serif; margin: 0 auto; padding: 16px; max-width: 1400px; }}
  h1 {{ font-size: 20px; margin: 0; }} h2 {{ font-size: 16px; margin: 24px 0 8px; }}
  h3 {{ font-size: 14px; margin: 16px 0 4px; }} h4 {{ margin: 0 0 8px; }}
  header {{ display: flex; gap: 16px; align-items: baseline; flex-wrap: wrap; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ text-align: left; padding: 3px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }}
  th {{ font-weight: 600; font-size: 12px; color: var(--muted); }}
  .muted {{ color: var(--muted); }} .count {{ color: var(--muted); font-weight: normal; }}
  .note {{ background: #2563eb22; border-left: 3px solid var(--accent); padding: 8px 12px; }}
  .status {{ padding: 1px 6px; border-radius: 8px; font-size: 12px; }}
  .status.active {{ background: #16a34a33; }} .status.pending {{ background: #ca8a0433; }}
  .status.ended {{ background: #dc262633; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; }}
  .card {{ border: 1px solid var(--line); border-radius: 8px; padding: 12px; }}
  .card.danger {{ border-color: #dc262688; }}
  label {{ display: block; margin: 4px 0; font-size: 12px; color: var(--muted); }}
  label.inline {{ display: inline-block; margin-right: 8px; }}
  input:not([type=checkbox]), select, textarea {{ display: block; width: 100%; box-sizing: border-box; font: inherit; }}
  label.inline input {{ display: inline; width: auto; }}
  form.inline {{ display: inline; }} button.small {{ font-size: 11px; }}
  button {{ margin-top: 8px; }} ul {{ padding-left: 18px; margin: 8px 0 0; font-size: 12px; }}
  code {{ font-size: 15px; font-weight: 600; letter-spacing: 1px; }}
  @media (max-width: 900px) {{ .cols {{ grid-template-columns: 1fr; }} }}
</style></head>
<body>
<header><h1>MedNova dev</h1><span class="muted">Laptop only. Updated {now}.
  <label class="inline"><input type="checkbox" id="live" checked> refresh every 3 s</label></span></header>
{note}
{top}
<div class="cols">
  <div>{create}</div>
  <div class="muted"><p>The phone picks up what you send at its next sync: when the app opens, on <b>Sync now</b>
  on Today, and every hour. There are no pushes yet, so tap Sync now to see a change at once.</p>
  <p>Refreshing pauses while you type in a form.</p></div>
</div>
<h2>To the phone: {selected}</h2>
{to_phone}
<h2>From the phone: {selected}</h2>
{from_phone}
<h2>The model, every patient</h2>
{metrics}
<script>
  // Drop the one-time note from the address, so a reload doesn't show it again
  const url = new URL(location.href);
  if (url.searchParams.has("note")) {{ url.searchParams.delete("note"); history.replaceState(null, "", url); }}
  // Remember the refresh switch across reloads
  const box = document.getElementById("live");
  try {{ box.checked = localStorage.getItem("dev-live") !== "off"; }} catch (e) {{}}
  box.addEventListener("change", () => {{ try {{ localStorage.setItem("dev-live", box.checked ? "on" : "off"); }} catch (e) {{}} }});
  // Reload every 3 seconds, but never while a form is being filled in
  let editing = false;
  document.addEventListener("input", () => {{ editing = true; }});
  setInterval(() => {{
    const focused = document.activeElement && ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)
      && document.activeElement !== box;
    if (box.checked && !editing && !focused) location.reload();
  }}, 3000);
</script>
</body></html>"""
