from pydantic import BaseModel, Field


class EnrollRequest(BaseModel):
    code: str = Field(min_length=8, max_length=12, examples=["K7QM-3XPA"])


class EnrollResponse(BaseModel):
    patient_name: str
    conditions: list[str]
    monitoring_days: int


class PushTokenRequest(BaseModel):
    push_token: str = Field(min_length=10, max_length=4096)
