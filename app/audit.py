"""The audit log: who did what in the care portal, for the admin's Audit page (GET /v1/admin/audit).

An entry holds IDs and field names only. Never a patient's name, a clinical value, a message's
text, an end-of-monitoring reason or a question to the assistant: those may hold anything, and the
log is read by admins, who see no patient data.

Call record() before the request's own commit, so the entry and the change it describes are saved
together or not at all.
"""
from typing import Literal
from uuid import UUID

from sqlalchemy.orm import Session

from app.models import AuditEntry

# The actions Careportal's AuditAction lists (openapi/proposed.json)
AuditAction = Literal[
    "signed_in",
    "patient.viewed",
    "patient.registered",
    "patient.updated",
    "patient.archived",
    "patient.restored",
    "patient.deleted",
    "prescription.replaced",
    "care_plan.replaced",
    "monitoring.ended",
    "message.sent",
    "check_in.requested",
    "staff.invited",
    "staff.updated",
    "model.rollout",
    "model.rollback",
    "settings.replaced",
    "note.signed",
    "note.addendum",
    "visit.started",
    "visit.signed",
    "visit.discarded",
    "assistant.asked",
    "request.answered",
    # For Careportal's proposed alerts and new enrollment code (its openapi/PROPOSED.md)
    "alert.reviewed",
    "enrollment.code_reissued",
    # The admin area's Monitoring page (app/routers/monitoring.py)
    "system_alert.acknowledged",
]


def record(
    db: Session,
    staff: dict,
    action: AuditAction,
    patient_id: UUID | None = None,
    detail: str | None = None,
) -> None:
    """Add one entry for what this staff member just did. The caller commits."""
    email = (staff.get("email") or "").lower()
    db.add(
        AuditEntry(
            actor_uid=str(staff.get("uid", ""))[:128],
            actor_email=email[:254],
            actor_name=(staff.get("name") or email or "Unknown")[:100],
            action=action,
            patient_id=patient_id,
            detail=detail[:300] if detail else None,
        )
    )
