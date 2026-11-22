"""The care portal's admin area: staff accounts, the audit log, the phone models' rollouts, and the
clinic's settings. Admins only, and admins see no patient data.

The paths and shapes are the ones Careportal proposed (openapi/proposed.json):

    GET   /v1/admin/staff                       every staff account
    POST  /v1/admin/staff                       invite someone, with a role
    PATCH /v1/admin/staff/{uid}                 change a role, or turn an account off or on
    GET   /v1/admin/audit                       who did what, newest first
    GET   /v1/admin/models                      each phone model family: live version, rollout, health, drift
    POST  /v1/admin/models/{id}/rollout         send a share of patients to a newer version (1 makes it live)
    POST  /v1/admin/models/{id}/rollback        stop the rollout, or go back to the previous live version
    GET   /v1/admin/settings                    clinic name, default monitoring days and alert thresholds
    PUT   /v1/admin/settings

The models here are the ones the phones run (the model_versions table, app/phone_models.py). The
server's scoring model is released and rolled back in the MLModel registry (its active.json), and
the Backend follows it with no step here.
"""
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.audit import AuditAction, record
from app.auth import current_admin
from app.clinic import ClinicSettings, ClinicSettingsUpdate, clinic_settings, save_clinic_settings
from app.config import settings
from app.db import get_db
from app.models import AuditEntry as AuditRow
from app.models import Enrollment, ModelMetric, ModelVersion, utc_now
from app.models import ModelStatus as ModelReport
from app.models import StaffAccount as StaffRow
from app.phone_models import pack_families
from app.push import notify
from app.staff_directory import DirectoryError, change_account, create_account

router = APIRouter(prefix="/v1/admin", tags=["Admin"])

ADMIN_ERRORS = {
    401: {"description": "Not signed in to Firebase"},
    403: {"description": "Not an admin"},
}
Role = Literal["nurse", "doctor", "admin"]

# What a phone reports when a model didn't work (POST /v1/me/models/status)
ERROR_STATUSES = {"failed", "rejected", "rolled_back", "error", "test_failed"}
HEALTH_WINDOW = timedelta(days=7)
# PSI: under 0.1 the same as training, over 0.25 a big shift
PSI_WATCH, PSI_DRIFTING = 0.1, 0.25
FAMILY_NAMES = {
    "parkinsons-risk": ("Parkinson's OFF risk", "Chance that an hour was OFF, from the watch's hourly features, on the phone"),
}


# ---------- Shapes (Careportal openapi/proposed.json) ----------


class StaffAccount(BaseModel):
    uid: str
    email: str
    display_name: str
    role: Role | None
    disabled: bool
    created_at: datetime
    last_sign_in_at: datetime | None


class StaffList(BaseModel):
    staff: list[StaffAccount]


class StaffInvite(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    display_name: str = Field(min_length=1, max_length=100)
    role: Role

    @field_validator("email")
    @classmethod
    def hospital_email(cls, email: str) -> str:
        email = email.strip().lower()
        domain = email.rsplit("@", 1)[-1] if "@" in email else ""
        if not domain or domain not in settings.staff_email_domains:
            raise ValueError("use a hospital email address")
        return email


class StaffUpdate(BaseModel):
    # null is a real value here: no access
    role: Role | None = None
    disabled: bool = None

    @model_validator(mode="after")
    def something_to_change(self):
        if not self.model_fields_set:
            raise ValueError("send role or disabled")
        if "disabled" in self.model_fields_set and self.disabled is None:
            raise ValueError("disabled must be true or false")
        return self


class AuditEntry(BaseModel):
    id: UUID
    at: datetime
    actor_email: str
    actor_name: str
    action: AuditAction
    patient_id: UUID | None
    detail: str | None


class AuditPage(BaseModel):
    total: int
    entries: list[AuditEntry]


class ModelRollout(BaseModel):
    version: str
    traffic_share: float
    started_at: datetime
    error_rate: float | None


class ModelStatus(BaseModel):
    id: str
    name: str
    purpose: str
    live_version: str
    previous_version: str | None
    available_versions: list[str]
    rollout: ModelRollout | None
    health: Literal["healthy", "degraded", "failing"]
    error_rate: float
    drift: Literal["none", "watch", "drifting"]
    evaluated_at: datetime


class ModelList(BaseModel):
    models: list[ModelStatus]


class RolloutRequest(BaseModel):
    version: str = Field(min_length=1, max_length=100)
    traffic_share: float = Field(gt=0, le=1)


# ---------- Staff ----------


def account_view(account: StaffRow) -> StaffAccount:
    return StaffAccount(
        uid=account.uid,
        email=account.email,
        display_name=account.display_name,
        role=account.role,
        disabled=account.disabled,
        created_at=account.created_at,
        last_sign_in_at=account.last_sign_in_at,
    )


@router.get("/staff", response_model=StaffList, responses=ADMIN_ERRORS)
def list_staff(admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Every staff account, by name."""
    accounts = db.scalars(select(StaffRow).order_by(func.lower(StaffRow.display_name))).all()
    return StaffList(staff=[account_view(a) for a in accounts])


@router.post(
    "/staff",
    status_code=status.HTTP_201_CREATED,
    response_model=StaffAccount,
    responses={**ADMIN_ERRORS, 409: {"description": "An account with this email exists"}},
)
def invite_staff(body: StaffInvite, admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Invite someone: creates their account with the role, and emails them a link to choose a password."""
    if db.scalar(select(StaffRow).where(StaffRow.email == body.email)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists.")
    try:
        uid = create_account(body.email, body.display_name, body.role) or f"local-{uuid4()}"
    except DirectoryError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from None
    account = StaffRow(uid=uid, email=body.email, display_name=body.display_name, role=body.role, managed=True)
    db.add(account)
    record(db, admin, "staff.invited", detail=f"{body.email} as {body.role}")
    db.commit()
    return account_view(account)


def active_admins(db: Session) -> int:
    return db.scalar(
        select(func.count()).select_from(StaffRow).where(StaffRow.role == "admin", StaffRow.disabled.is_(False))
    )


@router.patch(
    "/staff/{uid}",
    response_model=StaffAccount,
    responses={**ADMIN_ERRORS, 404: {"description": "No such account"}, 409: {"description": "Your own account, or the last admin"}},
)
def update_staff(uid: str, body: StaffUpdate, admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Change someone's role (null for no access), or turn their account off or on."""
    account = db.get(StaffRow, uid)
    if account is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such account.")
    if account.uid == admin["uid"]:
        raise HTTPException(status.HTTP_409_CONFLICT, "You can't change your own access. Ask another admin.")

    role = body.role if "role" in body.model_fields_set else account.role
    disabled = body.disabled if body.disabled is not None else account.disabled
    loses_admin = account.role == "admin" and not account.disabled and (role != "admin" or disabled)
    if loses_admin and active_admins(db) <= 1:
        raise HTTPException(status.HTTP_409_CONFLICT, "Keep at least one active admin.")

    try:
        change_account(account.uid, role, disabled)
    except DirectoryError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from None
    if "role" in body.model_fields_set:
        detail = f"{account.email}: role {account.role or 'none'} → {role or 'none'}"
    else:
        detail = f"{account.email}: turned {'off' if disabled else 'on'}"
    account.role, account.disabled, account.managed = role, disabled, True
    record(db, admin, "staff.updated", detail=detail)
    db.commit()
    return account_view(account)


# ---------- Audit log ----------


@router.get("/audit", response_model=AuditPage, responses=ADMIN_ERRORS)
def list_audit(
    action: AuditAction | None = Query(default=None),
    actor: str | None = Query(default=None, max_length=100, description="Part of an email"),
    patient_id: UUID | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    admin: dict = Depends(current_admin),
    db: Session = Depends(get_db),
):
    """The audit log, newest first. Entries hold IDs only: no names, no clinical data."""
    filters = []
    if action:
        filters.append(AuditRow.action == action)
    if actor and actor.strip():
        filters.append(AuditRow.actor_email.ilike(f"%{actor.strip().lower()}%"))
    if patient_id:
        filters.append(AuditRow.patient_id == patient_id)
    total = db.scalar(select(func.count()).select_from(AuditRow).where(*filters))
    rows = db.scalars(
        select(AuditRow).where(*filters).order_by(AuditRow.at.desc()).limit(limit).offset(offset)
    ).all()
    return AuditPage(
        total=total,
        entries=[
            AuditEntry(
                id=r.id, at=r.at, actor_email=r.actor_email, actor_name=r.actor_name,
                action=r.action, patient_id=r.patient_id, detail=r.detail,
            )
            for r in rows
        ],
    )


# ---------- Phone models ----------


def error_rate(db: Session, model_id: str) -> float | None:
    """The share of the last week's reports from phones about this model that were failures."""
    since = utc_now() - HEALTH_WINDOW
    reports = db.scalars(
        select(ModelReport.status).where(ModelReport.model_id == model_id, ModelReport.received_at >= since)
    ).all()
    if not reports:
        return None
    return round(sum(r in ERROR_STATUSES for r in reports) / len(reports), 4)


def drift_of(db: Session, model_id: str) -> tuple[str, datetime | None]:
    """The biggest input drift on the newest night with model metrics (scripts/compute_model_metrics.py)."""
    night = db.scalar(select(func.max(ModelMetric.night)).where(ModelMetric.model_id == model_id))
    if night is None:
        return "none", None
    rows = db.scalars(
        select(ModelMetric).where(ModelMetric.model_id == model_id, ModelMetric.night == night, ModelMetric.slice == "all")
    ).all()
    psis = [r.value for r in rows if r.name.startswith("psi_") and r.value is not None]
    evaluated = max((r.computed_at for r in rows), default=None)
    worst = max(psis, default=0.0)
    return ("drifting" if worst > PSI_DRIFTING else "watch" if worst > PSI_WATCH else "none"), evaluated


def family_versions(db: Session, family: str) -> list[ModelVersion]:
    return list(db.scalars(select(ModelVersion).where(ModelVersion.family == family).order_by(ModelVersion.version.desc())))


def family_view(db: Session, family: str) -> ModelStatus:
    versions = family_versions(db, family)
    live = next((v for v in versions if v.status == "active"), None)
    canary = next((v for v in versions if v.status == "canary" and v.rollout_percent > 0), None)
    retired = sorted(
        (v for v in versions if v.status == "retired"),
        key=lambda v: (v.rolled_out_at is not None, v.rolled_out_at or v.created_at, v.version),
        reverse=True,
    )
    live_errors = error_rate(db, live.model_id) if live else None
    drift, evaluated = drift_of(db, live.model_id) if live else ("none", None)
    rate = live_errors or 0.0
    name, purpose = FAMILY_NAMES.get(family, (family.replace("-", " ").capitalize(), f"The {family} model, on the phone"))
    return ModelStatus(
        id=family,
        name=name,
        purpose=purpose,
        live_version=live.model_id if live else "none",
        previous_version=retired[0].model_id if retired else None,
        available_versions=[v.model_id for v in versions],
        rollout=ModelRollout(
            version=canary.model_id,
            traffic_share=min(canary.rollout_percent, 99) / 100,
            started_at=canary.rolled_out_at or canary.created_at,
            error_rate=error_rate(db, canary.model_id),
        ) if canary else None,
        health="healthy" if rate < 0.01 else "degraded" if rate < 0.05 else "failing",
        error_rate=rate,
        drift=drift,
        evaluated_at=evaluated or utc_now(),
    )


def tell_phones(db: Session, family: str) -> None:
    """Push model_available to every monitored phone whose pack uses this family."""
    for enrollment in db.scalars(select(Enrollment).where(Enrollment.status == "active")):
        if family in pack_families(enrollment):
            notify(db, enrollment.patient_id, "model_available")


def find_family(db: Session, family: str) -> list[ModelVersion]:
    versions = family_versions(db, family)
    if not versions:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such model.")
    return versions


@router.get("/models", response_model=ModelList, responses=ADMIN_ERRORS)
def list_models(admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Each phone model family: its live and previous version, any rollout, health and drift."""
    families = db.scalars(select(ModelVersion.family).distinct().order_by(ModelVersion.family)).all()
    return ModelList(models=[family_view(db, family) for family in families])


@router.post(
    "/models/{model_id}/rollout",
    response_model=ModelStatus,
    responses={**ADMIN_ERRORS, 404: {"description": "No such model or version"}, 409: {"description": "Another version is rolling out"}},
)
def rollout(model_id: str, body: RolloutRequest, admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Give a newer version to a share of the family's patients (a canary). At traffic_share 1 it
    becomes the live version for everyone, and the old live version is kept to roll back to."""
    versions = find_family(db, model_id)
    chosen = next((v for v in versions if v.model_id == body.version), None)
    live = next((v for v in versions if v.status == "active"), None)
    if chosen is None or chosen is live:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No version {body.version} to roll out.")
    other = next((v for v in versions if v.status == "canary" and v.rollout_percent > 0 and v is not chosen), None)
    if other is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Version {other.model_id} is already rolling out.")

    now = utc_now()
    if body.traffic_share >= 1:
        if live is not None:
            live.status, live.rollout_percent = "retired", 0
            live.rolled_out_by, live.rolled_out_at = admin["uid"], now
        chosen.status, chosen.rollout_percent = "active", 100
        detail = f"{model_id} {chosen.model_id} made live"
    else:
        if chosen.status != "canary":
            chosen.rolled_out_at = now
        chosen.status = "canary"
        chosen.rollout_percent = max(1, round(body.traffic_share * 100))
        detail = f"{model_id} {chosen.model_id} at {chosen.rollout_percent}%"
    chosen.rolled_out_by = admin["uid"]
    record(db, admin, "model.rollout", detail=detail)
    db.commit()
    tell_phones(db, model_id)
    return family_view(db, model_id)


@router.post(
    "/models/{model_id}/rollback",
    response_model=ModelStatus,
    responses={**ADMIN_ERRORS, 404: {"description": "No such model"}, 409: {"description": "Nothing to roll back to"}},
)
def rollback(model_id: str, admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Stop the rollout in progress. With none, go back to the previous live version. Phones download
    the version they should run at their next sync, or at once with the push."""
    versions = find_family(db, model_id)
    view = family_view(db, model_id)
    now = utc_now()
    if view.rollout is not None:
        canary = next(v for v in versions if v.model_id == view.rollout.version)
        canary.status, canary.rollout_percent = "candidate", 0
        detail = f"{model_id} {canary.model_id} rollout stopped"
    elif view.previous_version is not None:
        live = next((v for v in versions if v.status == "active"), None)
        previous = next(v for v in versions if v.model_id == view.previous_version)
        if live is not None:
            live.status, live.rollout_percent = "candidate", 0
        previous.status, previous.rollout_percent = "active", 100
        previous.rolled_out_by, previous.rolled_out_at = admin["uid"], now
        detail = f"{model_id} back to {previous.model_id}"
    else:
        raise HTTPException(status.HTTP_409_CONFLICT, "Nothing to roll back to.")
    record(db, admin, "model.rollback", detail=detail)
    db.commit()
    tell_phones(db, model_id)
    return family_view(db, model_id)


# ---------- Clinic settings ----------


@router.get("/settings", response_model=ClinicSettings, responses=ADMIN_ERRORS)
def get_settings(admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """The clinic's name, default monitoring days and default alert thresholds."""
    return clinic_settings(db)


@router.put("/settings", response_model=ClinicSettings, responses=ADMIN_ERRORS)
def replace_settings(body: ClinicSettingsUpdate, admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Replace them. Patients whose care plan uses the defaults follow the new thresholds."""
    saved = save_clinic_settings(db, body, admin.get("name") or admin.get("email") or "Admin")
    record(db, admin, "settings.replaced", detail=f"Default monitoring days: {body.default_monitoring_days}")
    db.commit()
    return saved
