"""What the care team sends the patient app beyond messages: the care team's contacts and lab
results. Until now only the laptop's /dev page could send these; these are the signed-in versions,
for the care portal.

    GET  /v1/staff/patients/{id}/care-team                     the contacts on the app's Care tab
    PUT  /v1/staff/patients/{id}/care-team
    GET  /v1/staff/patients/{id}/labs
    POST /v1/staff/patients/{id}/labs                          with the report as a base64 PDF, if any

Appointments and the patient's requests (listing, booking, moving, cancelling, answering) are in
staff_appointments.py, which Careportal's Appointments tab uses. Each change reaches the phone with
a push and at its next sync, as from /dev.
"""
import base64
import binascii
from datetime import date
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit import record
from app.auth import current_staff
from app.db import get_db
from app.models import LabResult, Patient
from app.patient_data import lab_view
from app.push import notify
from app.schemas import LabOut

router = APIRouter(prefix="/v1/staff", tags=["Care portal"])

ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Not a hospital account, or not a nurse or doctor"},
    404: {"description": "No patient with this ID"},
}
MAX_PDF_BYTES = 5 * 1024 * 1024


# ---------- Shapes ----------


class CareContact(BaseModel):
    """One contact on the app's Care tab, in the shape the app reads."""

    doctor: str | None = Field(default=None, max_length=200)
    hospital: str | None = Field(default=None, max_length=200)
    clinic_phone: str | None = Field(default=None, max_length=30)
    hours: str | None = Field(default=None, max_length=100)


class CareTeam(BaseModel):
    contacts: list[CareContact] = Field(max_length=10)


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


# ---------- Helpers ----------


def find_patient(db: Session, patient_id: UUID) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No patient with this ID.")
    return patient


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
