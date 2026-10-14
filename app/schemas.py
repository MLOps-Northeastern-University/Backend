from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

# The diseases MedNova supports. Each one has a file in the packs folder.
Condition = Literal["heart_failure", "type_2_diabetes", "hypertension"]


# ---------- Patient app ----------

class EnrollRequest(BaseModel):
    code: str = Field(min_length=8, max_length=12, examples=["K7QM-3XPA"])


class EnrollResponse(BaseModel):
    patient_name: str
    conditions: list[str]
    monitoring_days: int


class PushTokenRequest(BaseModel):
    push_token: str = Field(min_length=10, max_length=4096)


class CarePlanResponse(BaseModel):
    patient_name: str
    conditions: list[str]
    monitoring_days: int
    enrolled_at: datetime | None
    packs: list[dict]
    # Filled in later, once the care portal can add them
    care_team: list[dict] = []
    prescriptions: list[dict] = []
    appointments: list[dict] = []
    lab_results: list[dict] = []


# ---------- Care portal ----------

class CreatePatientRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=200, examples=["Ayush Kumar"])
    phone: str = Field(
        min_length=7,
        max_length=30,
        pattern=r"^[0-9+\-() ]+$",
        examples=["+1 555 0100"],
    )
    conditions: list[Condition] = Field(min_length=1, max_length=3, examples=[["heart_failure"]])
    monitoring_days: int = Field(default=30, ge=1, le=90)

    @field_validator("conditions")
    @classmethod
    def remove_repeats(cls, conditions: list[str]) -> list[str]:
        return list(dict.fromkeys(conditions))


class CreatePatientResponse(BaseModel):
    patient_id: UUID
    one_time_code: str
    code_expires_at: datetime
    conditions: list[str]
    monitoring_days: int


EnrollmentStatus = Literal["pending", "active", "ended"]


class PatientSummary(BaseModel):
    """One row in the dashboard's patient list."""

    id: UUID
    full_name: str
    conditions: list[str]
    status: EnrollmentStatus
    code_expired: bool
    created_at: datetime
    enrolled_at: datetime | None


class PatientList(BaseModel):
    total: int
    patients: list[PatientSummary]


class PatientDetail(BaseModel):
    """Everything the dashboard shows on one patient's page."""

    id: UUID
    full_name: str
    phone: str
    conditions: list[str]
    created_at: datetime
    created_by: str | None

    status: EnrollmentStatus
    code_expired: bool
    code_expires_at: datetime | None
    enrolled_at: datetime | None
    monitoring_days: int
    monitoring_ends_at: datetime | None
    push_notifications_on: bool
