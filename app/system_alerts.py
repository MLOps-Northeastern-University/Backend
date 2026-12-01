"""System alerts: what's wrong with the service, in one table for the admin area's Monitoring page.

Three sources, one row per incident (SystemAlert, keyed so a repeat updates the row it opened):

    monitoring   Cloud Monitoring's alert policies (MLModel infra/monitoring.tf, engine.tf). Their
                 Pub/Sub channel pushes each incident here when it opens and when it closes
                 (POST /internal/alerts): {"incident": {...}, "version": "1.2"}
    ci           MLModel's and the Backend's workflows (Model_Pipeline/scripts/alerts.py), on the same
                 topic: {"alert": {"key", "title", "detail", "severity", "state", "url"}}
    drift        the nightly drift check (app/scoring/drift.py), straight from here

The emails those sources send are unchanged; this only keeps what they said, so the admin area can
show what's open and what happened. Nothing here is about a patient: the alerts a care team acts on
(a fall in a check-in) are the alerts table, which admins never see.
"""
import base64
import binascii
import json
import logging
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import SystemAlert, utc_now

logger = logging.getLogger("mednova.alerts")

SOURCES = ("monitoring", "ci", "drift")
SEVERITIES = ("critical", "warning", "info")
STATES = ("open", "closed")
# Cloud Monitoring's severity names (an alert policy's severity field), as ours
MONITORING_SEVERITY = {"critical": "critical", "error": "critical", "warning": "warning"}


class AlertMessageError(ValueError):
    """A message that isn't an alert this understands. It's dropped, not retried."""


def _clip(text, length: int) -> str | None:
    return None if text in (None, "") else str(text)[:length]


def _at(seconds) -> datetime | None:
    """A Unix time (Cloud Monitoring's started_at and ended_at) as a UTC datetime."""
    if seconds in (None, "", 0):
        return None
    try:
        return datetime.fromtimestamp(int(seconds), UTC)
    except (TypeError, ValueError, OverflowError):
        return None


def upsert(db: Session, *, key: str, source: str, title: str, state: str = "open", detail: str | None = None,
           severity: str = "warning", url: str | None = None, opened_at: datetime | None = None,
           closed_at: datetime | None = None) -> SystemAlert:
    """Open the alert for key, or update it. A closed alert that fires again opens again (and is no
    longer acknowledged). The caller commits."""
    if source not in SOURCES or state not in STATES:
        raise AlertMessageError(f"unknown source or state: {source}, {state}")
    severity = severity if severity in SEVERITIES else "warning"
    alert = db.scalar(select(SystemAlert).where(SystemAlert.key == key))
    now = utc_now()
    if alert is None:
        alert = SystemAlert(key=key, source=source, opened_at=opened_at or now)
        db.add(alert)
    elif state == "open" and alert.state == "closed":
        alert.opened_at = opened_at or now
        alert.acknowledged_by = alert.acknowledged_at = None
    alert.title = _clip(title, 200) or key
    if detail is not None:
        alert.detail = _clip(detail, 1000)
    if url is not None:
        alert.url = _clip(url, 1000)
    alert.severity = severity
    alert.state = state
    alert.closed_at = (closed_at or now) if state == "closed" else None
    alert.updated_at = now
    return alert


def close(db: Session, key: str, at: datetime | None = None) -> SystemAlert | None:
    """Close the alert for key if it's open. The caller commits."""
    alert = db.scalar(select(SystemAlert).where(SystemAlert.key == key))
    if alert is None or alert.state == "closed":
        return alert
    alert.state, alert.closed_at, alert.updated_at = "closed", at or utc_now(), utc_now()
    return alert


def from_incident(db: Session, incident: dict) -> SystemAlert:
    """A Cloud Monitoring incident (its Pub/Sub notification's incident)."""
    incident_id = incident.get("incident_id")
    if not incident_id:
        raise AlertMessageError("an incident without incident_id")
    state = "closed" if str(incident.get("state", "")).lower() == "closed" else "open"
    resource = incident.get("resource_display_name") or incident.get("resource_name")
    condition = incident.get("condition_name")
    detail = " · ".join(str(p) for p in (condition, resource) if p) or incident.get("summary")
    return upsert(
        db, key=f"monitoring:{incident_id}", source="monitoring",
        title=incident.get("policy_name") or incident.get("summary") or "Cloud Monitoring incident",
        state=state, detail=detail, url=incident.get("url"),
        severity=MONITORING_SEVERITY.get(str(incident.get("severity", "")).lower(), "warning"),
        opened_at=_at(incident.get("started_at")), closed_at=_at(incident.get("ended_at")),
    )


def from_ci(db: Session, alert: dict) -> SystemAlert:
    """A CI or pipeline alert (Model_Pipeline/scripts/alerts.py)."""
    key, title = alert.get("key"), alert.get("title")
    if not key or not title:
        raise AlertMessageError("a CI alert needs a key and a title")
    return upsert(db, key=f"ci:{key}"[:200], source="ci", title=title, state=alert.get("state", "open"),
                  detail=alert.get("detail"), severity=alert.get("severity", "warning"), url=alert.get("url"))


def from_pubsub(db: Session, envelope: dict) -> SystemAlert:
    """One Pub/Sub push: {"message": {"data": <base64 JSON>, ...}, "subscription": ...}."""
    try:
        data = base64.b64decode((envelope.get("message") or {}).get("data", ""), validate=True)
        body = json.loads(data.decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
        raise AlertMessageError(f"not a Pub/Sub message with JSON data: {exc}") from None
    if isinstance(body, dict) and isinstance(body.get("incident"), dict):
        return from_incident(db, body["incident"])
    if isinstance(body, dict) and isinstance(body.get("alert"), dict):
        return from_ci(db, body["alert"])
    raise AlertMessageError("neither an incident nor an alert")
