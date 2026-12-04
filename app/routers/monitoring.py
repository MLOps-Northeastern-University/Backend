"""The admin area's Monitoring page: the scoring model, the data it reads, and every system alert.

Admins only, and nothing here names or counts a single patient: the numbers are the nightly
model_metrics (groups of 5+ patients, app/model_metrics.py), the engine's own status, the MLModel
registry's files, and the system alerts (app/system_alerts.py).

    GET  /v1/admin/monitoring/status                     the strip at the top: engine, scoring, drift, alerts
    GET  /v1/admin/monitoring/metrics?nights=30           the nightly model_metrics rows, for the charts
    GET  /v1/admin/monitoring/scoring?hours=48            hours the engine scored, per hour
    GET  /v1/admin/monitoring/alerts                      system alerts, open first, newest first
    POST /v1/admin/monitoring/alerts/{id}/acknowledge     an admin has seen it (it stays open until its source closes it)
    GET  /v1/admin/monitoring/releases                    every version in the registry: manifest, test results, bias
    GET  /v1/admin/monitoring/drift-reports               the drift reports the nightly check wrote
"""
import logging
from datetime import date, datetime, timedelta
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.audit import record
from app.auth import current_admin
from app.config import settings
from app.db import get_db
from app.engine import EngineError, engine_client
from app.models import ModelMetric, Prediction, SystemAlert, as_utc, utc_now
from app.scoring import drift
from app.scoring.release import ReleaseError, active_release, registry_versions, version_files

logger = logging.getLogger("mednova.monitoring")

router = APIRouter(prefix="/v1/admin/monitoring", tags=["Admin"])

ERRORS = {401: {"description": "Not signed in to Firebase"}, 403: {"description": "Not an admin"}}
# The headline test results a release is shown with (metrics.json, the held-out patients): each the
# first of its names the release has. MLModel renamed "_within" to "_per_patient" (2026-12-03); v1 has
# the old names. rank_score is the score models are ranked by, only in releases since.
HEADLINE_METRICS = {
    "rank_score": ("test/overall/rank_score",),
    "off_auc_per_patient": ("test/state_now/off_auc_per_patient", "test/state_now/off_auc_within"),
    "dyskinetic_auc_per_patient": ("test/state_now/dyskinetic_auc_per_patient",
                                   "test/state_now/dyskinetic_auc_within"),
    "any_tremor_auc_per_patient": ("test/tremor_now/any_tremor_auc_per_patient",
                                   "test/tremor_now/any_tremor_auc_within"),
    "asleep_auc": ("test/sleep_now/asleep_auc",),
}


def headline(metrics: dict) -> dict[str, float]:
    """The HEADLINE_METRICS a release's metrics have, by the first of each one's names it has."""
    out = {}
    for key, names in HEADLINE_METRICS.items():
        value = next((metrics[n] for n in names if isinstance(metrics.get(n), (int, float))), None)
        if value is not None:
            out[key] = float(value)
    return out


# ---------- Shapes ----------

class EngineStatus(BaseModel):
    reachable: bool
    ready: bool = False
    model_id: str | None = None
    version: int | None = None
    candidate: str | None = None
    labels: list[str] = []
    loaded_at: str | None = None
    previous_version: int | None = None
    last_check: str | None = None
    last_error: str | None = None


class ScoringStatus(BaseModel):
    last_scored_at: datetime | None
    hours_last_24h: int


class DriftOutput(BaseModel):
    """One output's drift: P(OFF), P(dyskinetic) or P(any tremor) (app/scoring/drift.py, OUTPUTS)."""
    output: str                    # p_off, p_dyskinetic, p_any_tremor
    metric: str                    # psi_<output>
    checked: bool                  # False when the release has no reference for it
    latest_night: date | None
    latest_psi: float | None
    nights_over: int


class DriftStatus(BaseModel):
    # P(OFF)'s, as before; outputs has every output's, P(OFF) first. Any of them over the rule asks for a retrain.
    checked: bool                  # False when the release has no prediction reference
    latest_night: date | None
    latest_psi: float | None
    nights_over: int
    nights_needed: int
    limit: float
    outputs: list[DriftOutput] = []


class AlertCounts(BaseModel):
    open: int
    acknowledged: int


class MonitoringStatus(BaseModel):
    model_id: str | None
    engine: EngineStatus
    scoring: ScoringStatus
    drift: DriftStatus
    alerts: AlertCounts


class MetricRow(BaseModel):
    night: date
    model_id: str | None           # empty for numbers about the data, like worn_hour_share
    name: str
    slice: str
    value: float | None
    count: int
    details: dict | None = None


class MetricsPage(BaseModel):
    model_id: str | None
    nights: int
    rows: list[MetricRow]


class ScoringHour(BaseModel):
    hour: datetime
    hours_scored: int


class ScoringPage(BaseModel):
    hours: list[ScoringHour]


class SystemAlertOut(BaseModel):
    id: UUID
    source: Literal["monitoring", "ci", "drift"]
    title: str
    detail: str | None
    severity: Literal["critical", "warning", "info"]
    state: Literal["open", "closed"]
    opened_at: datetime
    closed_at: datetime | None
    url: str | None
    acknowledged_by: str | None
    acknowledged_at: datetime | None


class AlertList(BaseModel):
    alerts: list[SystemAlertOut]
    open: int


class BiasCheck(BaseModel):
    label: str
    metric: str
    column: str
    gap: float | None
    max_gap: float
    worst_group: str | None
    status: str


class ReleaseOut(BaseModel):
    version: int
    model_id: str
    candidate: str | None
    active: bool
    mlflow_run_id: str | None
    split_hash: str | None
    runs_on: str | None
    drift_reference: bool          # its stats.json has the P(OFF) reference the drift check needs
    test_hours: int | None
    headline: dict[str, float]     # HEADLINE_METRICS that the release has
    bias_passed: bool | None
    bias_failed: list[BiasCheck]


class ReleaseList(BaseModel):
    family: str
    active_version: int | None
    mlflow_url: str | None
    releases: list[ReleaseOut]


class DriftReport(BaseModel):
    name: str
    location: str
    written_at: datetime | None


class DriftReportList(BaseModel):
    reports: list[DriftReport]


# ---------- Helpers ----------

def _released_model_id(db: Session) -> tuple[str | None, object | None]:
    """The released model's id (and the release), else the newest model the metrics name."""
    try:
        release = active_release()
        return release.model_id, release
    except ReleaseError as exc:
        logger.warning("monitoring without the registry: %s", exc)
    newest = db.scalar(select(ModelMetric.model_id).where(ModelMetric.model_id.is_not(None))
                       .order_by(ModelMetric.night.desc()).limit(1))
    return newest, None


def _engine_status() -> EngineStatus:
    engine = engine_client()
    if engine is None:
        return EngineStatus(reachable=False, last_error="No engine to ask (ENGINE_URL isn't set).")
    try:
        found = engine.status()
    except EngineError as exc:
        return EngineStatus(reachable=False, last_error=str(exc))
    keep = {k: found.get(k) for k in EngineStatus.model_fields if k not in ("reachable", "labels")}
    return EngineStatus(reachable=True, labels=found.get("labels") or [], **keep)


def _alert_out(alert: SystemAlert) -> SystemAlertOut:
    return SystemAlertOut(
        id=alert.id, source=alert.source, title=alert.title, detail=alert.detail, severity=alert.severity,
        state=alert.state, opened_at=as_utc(alert.opened_at), closed_at=as_utc(alert.closed_at), url=alert.url,
        acknowledged_by=alert.acknowledged_by, acknowledged_at=as_utc(alert.acknowledged_at),
    )


# ---------- Endpoints ----------

@router.get("/status", response_model=MonitoringStatus, responses=ERRORS)
def monitoring_status(admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """The strip at the top of the page."""
    model_id, release = _released_model_id(db)
    now = utc_now()
    last_scored = db.scalar(select(func.max(Prediction.received_at)).where(Prediction.source == "server"))
    hours_24h = db.scalar(select(func.count()).select_from(Prediction).where(
        Prediction.source == "server", Prediction.final.is_(True), Prediction.hour_start >= now - timedelta(hours=24)))
    outputs = []
    for output in drift.OUTPUTS:
        name = f"psi_{output}"
        newest = None
        if model_id:
            newest = db.scalar(select(ModelMetric).where(ModelMetric.model_id == model_id, ModelMetric.name == name)
                               .order_by(ModelMetric.night.desc()).limit(1))
        outputs.append(DriftOutput(
            output=output, metric=name,
            checked=release is None or drift.reference_stats(release.stats, output) is not None,
            latest_night=newest.night if newest else None, latest_psi=newest.value if newest else None,
            nights_over=drift.nights_over(db, model_id, newest.night, name) if newest else 0))
    latest = None
    if model_id:
        latest = db.scalar(select(ModelMetric).where(ModelMetric.model_id == model_id, ModelMetric.name == drift.METRIC)
                           .order_by(ModelMetric.night.desc()).limit(1))
    checked = release is None or drift.reference_stats(release.stats) is not None
    open_count, acked = db.execute(select(
        func.count().filter(SystemAlert.state == "open"),
        func.count().filter(SystemAlert.state == "open", SystemAlert.acknowledged_at.is_not(None)),
    )).one()
    return MonitoringStatus(
        model_id=model_id,
        engine=_engine_status(),
        scoring=ScoringStatus(last_scored_at=as_utc(last_scored), hours_last_24h=hours_24h or 0),
        drift=DriftStatus(checked=checked, latest_night=latest.night if latest else None,
                          latest_psi=latest.value if latest else None,
                          nights_over=drift.nights_over(db, model_id, latest.night) if latest else 0,
                          nights_needed=drift.MIN_NIGHTS, limit=drift.PSI_LIMIT, outputs=outputs),
        alerts=AlertCounts(open=open_count, acknowledged=acked),
    )


@router.get("/metrics", response_model=MetricsPage, responses=ERRORS)
def monitoring_metrics(nights: int = Query(30, ge=1, le=180), admin: dict = Depends(current_admin),
                       db: Session = Depends(get_db)):
    """The released model's nightly numbers and the data's, for the last nights (oldest first)."""
    model_id, _ = _released_model_id(db)
    since = utc_now().date() - timedelta(days=nights)
    rows = db.scalars(
        select(ModelMetric).where(ModelMetric.night >= since,
                                  (ModelMetric.model_id == model_id) | ModelMetric.model_id.is_(None))
        .order_by(ModelMetric.night, ModelMetric.name, ModelMetric.slice)
    ).all()
    return MetricsPage(model_id=model_id, nights=nights, rows=[
        MetricRow(night=r.night, model_id=r.model_id, name=r.name, slice=r.slice, value=r.value, count=r.count,
                  details=r.details) for r in rows])


@router.get("/scoring", response_model=ScoringPage, responses=ERRORS)
def monitoring_scoring(hours: int = Query(48, ge=1, le=168), admin: dict = Depends(current_admin),
                       db: Session = Depends(get_db)):
    """How many hours the engine scored (final scores), per hour, for the last hours."""
    now = utc_now().replace(minute=0, second=0, microsecond=0)
    start = now - timedelta(hours=hours - 1)
    counts = dict(db.execute(
        select(Prediction.hour_start, func.count()).where(Prediction.source == "server", Prediction.final.is_(True),
                                                          Prediction.hour_start >= start)
        .group_by(Prediction.hour_start)).all())
    counts = {as_utc(k): v for k, v in counts.items()}
    return ScoringPage(hours=[ScoringHour(hour=start + timedelta(hours=i), hours_scored=counts.get(start + timedelta(hours=i), 0))
                              for i in range(hours)])


@router.get("/alerts", response_model=AlertList, responses=ERRORS)
def monitoring_alerts(state: Literal["open", "closed"] | None = None,
                      source: Literal["monitoring", "ci", "drift"] | None = None,
                      limit: int = Query(100, ge=1, le=500), admin: dict = Depends(current_admin),
                      db: Session = Depends(get_db)):
    """System alerts, open ones first, then newest first."""
    query = select(SystemAlert)
    if state:
        query = query.where(SystemAlert.state == state)
    if source:
        query = query.where(SystemAlert.source == source)
    query = query.order_by(case((SystemAlert.state == "open", 0), else_=1), SystemAlert.opened_at.desc()).limit(limit)
    alerts = db.scalars(query).all()
    open_count = db.scalar(select(func.count()).select_from(SystemAlert).where(SystemAlert.state == "open"))
    return AlertList(alerts=[_alert_out(a) for a in alerts], open=open_count or 0)


@router.post("/alerts/{alert_id}/acknowledge", response_model=SystemAlertOut,
             responses={**ERRORS, 404: {"description": "No such alert"}})
def acknowledge_alert(alert_id: UUID, admin: dict = Depends(current_admin), db: Session = Depends(get_db)):
    """Mark an alert as seen. An incident or a drift alert stays open until its source closes it (the
    incident ends, drift goes back under the line); a CI alert has nothing that would close it, so seeing
    it closes it."""
    alert = db.get(SystemAlert, alert_id)
    if alert is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such alert.")
    if alert.acknowledged_at is None:
        alert.acknowledged_by = (admin.get("name") or admin.get("email") or "An admin")[:100]
        alert.acknowledged_at = utc_now()
        if alert.source == "ci" and alert.state == "open":
            alert.state, alert.closed_at = "closed", alert.acknowledged_at
        record(db, admin, "system_alert.acknowledged", detail=alert.title)
        db.commit()
    return _alert_out(alert)


@router.get("/releases", response_model=ReleaseList, responses=ERRORS)
def monitoring_releases(admin: dict = Depends(current_admin)):
    """Every version in the registry, newest first, with its test results and bias checks."""
    try:
        active = active_release().version
    except ReleaseError:
        active = None
    try:
        versions = registry_versions()
    except Exception as exc:
        logger.warning("can't list the registry: %s", exc)
        versions = [active] if active else []
    releases = []
    for version in reversed(versions):
        files = version_files(version)
        manifest, metrics, bias = files["manifest"] or {}, files["metrics"] or {}, files["bias"] or {}
        candidate = manifest.get("candidate")
        judged = (bias.get("candidates") or {}).get(candidate) if candidate else None
        failed = [BiasCheck(label=c.get("label", ""), metric=c.get("metric", ""), column=c.get("column", ""),
                            gap=c.get("gap"), max_gap=c.get("max_gap", 0), worst_group=c.get("worst_group"),
                            status=c.get("status", ""))
                  for c in (judged or {}).get("checks", []) if c.get("status") not in ("pass", "skipped")]
        hours = metrics.get("test/state_now/hours")
        releases.append(ReleaseOut(
            version=version, model_id=manifest.get("model_id") or f"{settings.model_family}-v{version}",
            candidate=candidate, active=version == active, mlflow_run_id=manifest.get("mlflow_run_id"),
            split_hash=manifest.get("split_hash"), runs_on=manifest.get("runs_on"),
            drift_reference=drift.reference_stats(files["stats"] or {}) is not None,
            test_hours=int(hours) if isinstance(hours, (int, float)) else None,
            headline=headline(metrics),
            bias_passed=judged.get("passed") if judged else None, bias_failed=failed,
        ))
    return ReleaseList(family=settings.model_family, active_version=active, mlflow_url=settings.mlflow_url,
                       releases=releases)


@router.get("/drift-reports", response_model=DriftReportList, responses=ERRORS)
def monitoring_drift_reports(admin: dict = Depends(current_admin)):
    """The drift reports the nightly check wrote (settings.drift_reports), newest first."""
    location = settings.drift_reports.rstrip("/")
    reports: list[DriftReport] = []
    try:
        if location.startswith("gs://"):
            from google.cloud import storage

            bucket, _, prefix = location.removeprefix("gs://").partition("/")
            for blob in storage.Client().list_blobs(bucket, prefix=prefix + "/"):
                if blob.name.endswith(".json"):
                    reports.append(DriftReport(name=blob.name.rsplit("/", 1)[-1], location=f"gs://{bucket}/{blob.name}",
                                               written_at=blob.updated))
        else:
            from pathlib import Path

            for path in Path(location).glob("*.json"):
                reports.append(DriftReport(name=path.name, location=str(path),
                                           written_at=datetime.fromtimestamp(path.stat().st_mtime).astimezone()))
    except Exception as exc:
        logger.warning("can't list the drift reports: %s", exc)
    reports.sort(key=lambda r: r.written_at or datetime.min.astimezone(), reverse=True)
    return DriftReportList(reports=reports)
