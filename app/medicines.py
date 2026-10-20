from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Prescription
from app.schemas import MedicineOut


def current_medicines(db: Session, patient_id: UUID) -> list[MedicineOut]:
    """The medicines a patient should take now (not ended), by name.

    Used by the patient's care plan and by the care portal.
    """
    rows = db.scalars(
        select(Prescription)
        .where(Prescription.patient_id == patient_id, Prescription.ended_at.is_(None))
        .order_by(Prescription.name)
    ).all()
    return [MedicineOut(id=row.id, name=row.name, dose=row.dose, times=row.times) for row in rows]
