from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Enrollment, Patient
from app.security import hash_secret, new_enrollment_code, normalize_code


def create_patient_with_code(
    db: Session,
    full_name: str,
    phone: str,
    conditions: list[str],
    monitoring_days: int = 30,
) -> tuple[Patient, str]:
    """What the nurse does at discharge: create the patient and a one-time code.

    Used by scripts/create_test_patient.py now, and by the care portal's
    POST /v1/staff/patients endpoint later.
    """
    code = new_enrollment_code()
    patient = Patient(full_name=full_name, phone=phone, conditions=conditions)
    patient.enrollment = Enrollment(
        code_hash=hash_secret(normalize_code(code)),
        code_expires_at=datetime.now(timezone.utc) + timedelta(hours=settings.code_valid_hours),
        monitoring_days=monitoring_days,
    )
    db.add(patient)
    db.commit()
    return patient, code
