from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Enrollment, Patient
from app.security import hash_secret, new_enrollment_code, normalize_code


def create_patient_with_code(
    db: Session,
    full_name: str,
    phone: str,
    age: int,
    sex: str,
    conditions: list[str],
    monitoring_days: int = 30,
    created_by: str | None = None,
    affected_side: str | None = None,
    dbs: bool | None = None,
) -> tuple[Patient, str]:
    """What the nurse does at discharge: create the patient and a one-time code.

    Used by POST /v1/staff/patients and by scripts/create_test_patient.py.
    The real code is returned only here; the database keeps a scrambled copy.
    """
    code = new_enrollment_code()
    patient = Patient(
        full_name=full_name,
        phone=phone,
        age=age,
        sex=sex,
        conditions=conditions,
        created_by=created_by,
        affected_side=affected_side,
        dbs=dbs,
    )
    patient.enrollment = Enrollment(
        code_hash=hash_secret(normalize_code(code)),
        code_expires_at=datetime.now(UTC) + timedelta(hours=settings.code_valid_hours),
        monitoring_days=monitoring_days,
    )
    db.add(patient)
    db.commit()
    return patient, code
