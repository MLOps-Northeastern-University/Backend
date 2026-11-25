"""The models the phone runs on itself, and which one each patient gets.

The registry is the model_versions table; scripts/seed_models.py adds the demo
models to it. The model files are not in git (the data file check blocks
.tflite). Copy the app's demo models into the models folder to serve them:
AndroidApp/app/src/main/assets/demo/models/parkinsons-risk-demo-v*.tflite.
A model whose file is missing is simply not offered. Next to a model's file,
<model_id>.stats.json holds its training statistics for the drift metrics
(scripts/make_training_stats.py).
"""
import hashlib
import json
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Enrollment, ModelVersion
from app.packs import load_pack

# The models folder sits next to the app folder
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# The wrist features the Parkinson's demo model reads (the app's HourFeatures.NAMES, feature spec 3)
WRIST_FEATURES = ["move_mean", "move_std", "move_p95", "still_fraction", "tremor_mean", "tremor_p95", "tremor_ratio"]


def parkinsons_demo(version: int, expected: tuple[float, float]) -> dict:
    """The entry the app's FakeServer.parkinsonsModelEntry builds, without the file's size and sha256."""
    return {
        "pack_id": "parkinsons",
        "family": "parkinsons-risk",
        "model_id": f"parkinsons-risk-demo-v{version}",
        "version": version,
        "feature_spec_version": 3,
        "min_app_version": "1.0.0",
        "inputs": WRIST_FEATURES,
        "output": {"name": "off_risk", "nudge_above": 0.8},
        # Fixed inputs with the answers this version gives. The phone runs them
        # before using a downloaded model, so a wrong file, or a model that loads
        # but computes something else, is refused and reported to
        # POST /v1/me/models/status. Each version has its own expected answers.
        "test_cases": [
            {"inputs": [0.03, 0.03, 0.08, 0.6, 0.08, 0.12, 1.2], "expected": [expected[0]], "tolerance": 0.01},
            {"inputs": [0.07, 0.06, 0.17, 0.12, 0.011, 0.014, 0.157], "expected": [expected[1]], "tolerance": 0.01},
        ],
    }


# What scripts/seed_models.py registers: v1 for every patient, v2 ready for a canary
DEMO_MODELS = [
    (parkinsons_demo(1, (0.9896, 0.1142)), "active", 100),
    (parkinsons_demo(2, (0.9883, 0.1031)), "candidate", 0),
]


def read_training_stats(model_id: str) -> dict | None:
    """The model's training statistics from models/<model_id>.stats.json, or None."""
    path = MODELS_DIR / f"{model_id}.stats.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def register_model(db: Session, entry: dict, status: str = "candidate", rollout_percent: int = 0) -> ModelVersion | None:
    """Add a model from the models folder to the registry, with its file's size and
    sha256 and its training statistics. None when the file isn't there. A model
    already registered keeps its rollout; only missing training statistics are added."""
    # Nor is its file read again: phones are given the sha256 stored here, so a
    # .tflite replaced under the same model_id would fail their check. A changed
    # model needs a new model_id.
    existing = db.get(ModelVersion, entry["model_id"])
    if existing is not None:
        if existing.training_stats is None:
            existing.training_stats = read_training_stats(existing.model_id)
            db.commit()
        return existing
    path = MODELS_DIR / f"{entry['model_id']}.tflite"
    if not path.is_file():
        return None
    data = path.read_bytes()
    model = ModelVersion(
        **entry,
        tflite_path=path.name,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        training_stats=read_training_stats(entry["model_id"]),
        status=status,
        rollout_percent=rollout_percent,
    )
    db.add(model)
    db.commit()
    return model


def model_file(model: ModelVersion | None) -> Path | None:
    """The model's file in the models folder, or None when it isn't there."""
    if model is None:
        return None
    # Only the file name is used, so a tflite_path can never point outside the
    # models folder
    path = MODELS_DIR / Path(model.tflite_path).name
    return path if path.is_file() else None


def model_entry(model: ModelVersion | None) -> dict | None:
    """The model as GET /v1/me/models lists it, or None when its file isn't here."""
    if model_file(model) is None:
        return None
    return {
        "pack_id": model.pack_id,
        "family": model.family,
        "model_id": model.model_id,
        "version": model.version,
        "feature_spec_version": model.feature_spec_version,
        "min_app_version": model.min_app_version,
        "inputs": model.inputs,
        "output": model.output,
        "test_cases": model.test_cases,
        "file": f"/v1/me/models/{model.model_id}/file",
        "sha256": model.sha256,
        "size_bytes": model.size_bytes,
    }


def rollout_bucket(patient_id: UUID, model_id: str) -> int:
    """A number from 0 to 99 for this patient and model, the same every time.
    Patients under a canary's rollout_percent get it, so raising the percent
    keeps the patients who already have it. Each model splits patients afresh."""
    # sha256 rather than Python's hash(), which changes from one process to the
    # next, so every API instance and restart puts a patient in the same bucket
    digest = hashlib.sha256(f"{model_id}:{patient_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100


def family_rollout(db: Session, family: str) -> tuple[ModelVersion | None, ModelVersion | None]:
    """The family's newest canary and newest active model."""
    # Nothing in the table stops two canaries or two actives in one family, so
    # the highest version of each wins
    models = db.scalars(
        select(ModelVersion)
        .where(ModelVersion.family == family, ModelVersion.status.in_(("canary", "active")))
        .order_by(ModelVersion.version.desc())
    ).all()
    canary = next((m for m in models if m.status == "canary"), None)
    active = next((m for m in models if m.status == "active"), None)
    return canary, active


def pack_families(enrollment: Enrollment) -> list[str]:
    """The model families the patient's condition packs name, like "parkinsons-risk"."""
    families = (load_pack(condition).get("model") for condition in enrollment.patient.conditions)
    return [family for family in families if family]


def assigned_model(db: Session, enrollment: Enrollment) -> ModelVersion | None:
    """The model this patient gets: the one set from /dev, else their pack's
    canary if they are in its share, else the pack's active model."""
    if enrollment.model_id is not None:
        return db.get(ModelVersion, enrollment.model_id) if enrollment.model_id else None  # "" means no model
    # Packs in the order of the patient's conditions: the first family with a
    # canary they fall under, or with an active model, decides. A family with
    # neither is skipped, so a patient may get the next pack's model.
    for family in pack_families(enrollment):
        canary, active = family_rollout(db, family)
        if canary and rollout_bucket(enrollment.patient_id, canary.model_id) < canary.rollout_percent:
            return canary
        if active:
            return active
    return None


def downloadable_model_ids(db: Session, enrollment: Enrollment) -> set[str]:
    """The models this patient's phone may download: the one it should run, the
    one before it, and each pack's active model, so a phone on a canary can go back."""
    # GET /v1/me/models/{model_id}/file serves only these, so a phone can't fetch
    # a candidate, or another patient's canary, by guessing its model_id
    current = assigned_model(db, enrollment)
    ids = {current.model_id if current else None, enrollment.previous_model_id}
    for family in pack_families(enrollment):
        _, active = family_rollout(db, family)
        ids.add(active.model_id if active else None)
    return ids - {None}
