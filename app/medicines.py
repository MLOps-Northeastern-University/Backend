from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Prescription, as_utc, utc_now
from app.schemas import Medicine, MedicineOut, PrescribedMedicine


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


def prescribed_medicines(db: Session, patient_id: UUID) -> list[PrescribedMedicine]:
    """current_medicines, with who prescribed each one and since when. For the
    patient's care plan."""
    rows = db.scalars(
        select(Prescription)
        .where(Prescription.patient_id == patient_id, Prescription.ended_at.is_(None))
        .order_by(Prescription.name)
    ).all()
    return [
        PrescribedMedicine(
            id=row.id,
            name=row.name,
            dose=row.dose,
            times=row.times,
            prescribed_by=row.prescribed_by,
            updated_at=as_utc(row.started_at),
        )
        for row in rows
    ]


def replace_prescription(
    db: Session, patient_id: UUID, medicines: list[Medicine], prescribed_by: str
) -> list[MedicineOut]:
    """Replace the patient's medicines with this list. The old ones are kept
    as history, marked as ended, and every new one gets a new id.

    Used by the care portal and the /dev page.
    """
    now = utc_now()

    # End everything the patient is taking now
    current = db.scalars(
        select(Prescription).where(Prescription.patient_id == patient_id, Prescription.ended_at.is_(None))
    )
    for old in current:
        old.ended_at = now

    # Start the new list
    db.add_all(
        Prescription(
            patient_id=patient_id,
            name=medicine.name,
            dose=medicine.dose,
            times=medicine.times,
            prescribed_by=prescribed_by,
            started_at=now,
        )
        for medicine in medicines
    )
    db.commit()

    return current_medicines(db, patient_id)
