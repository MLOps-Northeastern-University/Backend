"""The care portal's assistant (Careportal openapi/proposed.json, PROPOSED.md item 9).

    POST /v1/staff/patients/{id}/assistant/questions

Not connected to a language model yet. Which model, and the data agreement a hosted one would need
(Careportal ARCHITECTURE.md decision 11), are still open. Until then it answers from the patient's
own MedNova data by topic, with the same rules the real one must keep: read-only, every statement
from the patient's data with its source, and "I can't tell" when the data can't answer. The
question is never stored or logged; the audit entry says only who asked about whom.
"""
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit import record
from app.auth import current_staff
from app.db import get_db
from app.medicines import current_medicines
from app.models import ClinicianNote, Patient, Visit
from app.routers.staff_live import compute_summary

router = APIRouter(prefix="/v1/staff", tags=["Assistant"])

NOT_CONNECTED = "The assistant isn't connected to a language model yet, so it answers by topic from this patient's data."
TOPICS = {
    "medicines": ("medicine", "medication", "dose", "levodopa", "prescri", "pill", "drug"),
    "monitoring": ("off", "tremor", "watch", "wear", "sync", "adherence", "symptom", "trend", "week"),
    "visits": ("visit", "updrs", "exam", "hoehn", "moca", "plan", "clinic", "seen"),
    "notes": ("note", "call", "phone"),
}


class AssistantQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class AssistantSource(BaseModel):
    kind: Literal["monitoring_summary", "monitoring_trend", "visit", "medicines", "messages", "notes"]
    label: str
    visit_id: UUID | None


class AssistantAnswer(BaseModel):
    answer: str
    sources: list[AssistantSource]


def topics_of(question: str) -> list[str]:
    text = question.lower()
    found = [topic for topic, words in TOPICS.items() if any(word in text for word in words)]
    return found or ["monitoring", "medicines", "visits"]


@router.post(
    "/patients/{patient_id}/assistant/questions",
    response_model=AssistantAnswer,
    responses={401: {"description": "Not signed in"}, 403: {"description": "Not a nurse or doctor"}, 404: {"description": "No patient with this ID"}},
)
def ask(patient_id: UUID, body: AssistantQuestion, staff: dict = Depends(current_staff), db: Session = Depends(get_db)):
    """Answer a question about one patient from that patient's MedNova data only. Changes nothing."""
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")

    lines, sources = [NOT_CONNECTED], []
    for topic in topics_of(body.question):
        if topic == "monitoring":
            s = compute_summary(db, patient)
            if s.off_hours_per_day is None and s.wear_time is None:
                lines.append("There's no watch data in the last 14 days, so I can't tell how monitoring is going.")
            else:
                parts = []
                if s.off_hours_per_day is not None:
                    base = f" (first week: {s.off_hours_baseline} h)" if s.off_hours_baseline is not None else ""
                    parts.append(f"OFF {s.off_hours_per_day} h a day{base}")
                if s.dose_adherence is not None:
                    parts.append(f"{round(s.dose_adherence * 100)}% of doses logged")
                if s.wear_time is not None:
                    parts.append(f"watch worn {round(s.wear_time * 100)}% of waking hours")
                lines.append("Last 14 days: " + ", ".join(parts) + ".")
            sources.append(AssistantSource(kind="monitoring_summary", label="Monitoring, last 14 days", visit_id=None))
        elif topic == "medicines":
            medicines = current_medicines(db, patient.id)
            if medicines:
                listed = "; ".join(f"{m.name} {m.dose} at {', '.join(m.times)}" for m in medicines)
                lines.append(f"Current medicines: {listed}.")
            else:
                lines.append("No medicines are prescribed in MedNova.")
            sources.append(AssistantSource(kind="medicines", label="Current prescription", visit_id=None))
        elif topic == "visits":
            visit = db.scalar(
                select(Visit).where(Visit.patient_id == patient.id, Visit.status == "signed")
                .order_by(Visit.visited_at.desc()).limit(1)
            )
            if visit is None:
                lines.append("There's no signed visit yet.")
            else:
                facts = [f"{visit.setting} visit, {visit.medication_state or 'ON/OFF not recorded'}"]
                if visit.updrs_part3_total is not None:
                    facts.append(f"MDS-UPDRS Part III {visit.updrs_part3_total}")
                if visit.hoehn_yahr is not None:
                    facts.append(f"Hoehn and Yahr {visit.hoehn_yahr:g}")
                if visit.next_visit_on:
                    facts.append(f"next visit {visit.next_visit_on.isoformat()}")
                lines.append("Last signed visit: " + ", ".join(facts) + ".")
                sources.append(AssistantSource(kind="visit", label=f"Visit on {visit.visited_at.date().isoformat()}", visit_id=visit.id))
        elif topic == "notes":
            count = len(db.scalars(
                select(ClinicianNote.id).where(ClinicianNote.patient_id == patient.id, ClinicianNote.signed_at.is_not(None))
            ).all())
            lines.append(f"There are {count} signed notes; open Notes to read them.")
            sources.append(AssistantSource(kind="notes", label="Signed notes", visit_id=None))

    # Who asked about whom; never the question, which may hold anything
    record(db, staff, "assistant.asked", patient_id=patient.id)
    db.commit()
    return AssistantAnswer(answer="\n".join(lines), sources=sources)
