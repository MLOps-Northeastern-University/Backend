"""The models the phone runs on itself, and which one each patient gets.

The model files are not in git (the data file check blocks .tflite). Copy the
app's demo models into the models folder to serve them:
AndroidApp/app/src/main/assets/demo/models/parkinsons-risk-demo-v*.tflite.
A model whose file is missing is simply not offered.
"""
import hashlib
from functools import lru_cache
from pathlib import Path

from app.models import Enrollment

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
        "test_cases": [
            {"inputs": [0.03, 0.03, 0.08, 0.6, 0.08, 0.12, 1.2], "expected": [expected[0]], "tolerance": 0.01},
            {"inputs": [0.07, 0.06, 0.17, 0.12, 0.011, 0.014, 0.157], "expected": [expected[1]], "tolerance": 0.01},
        ],
    }


CATALOG = {
    entry["model_id"]: entry
    for entry in (parkinsons_demo(1, (0.9896, 0.1142)), parkinsons_demo(2, (0.9883, 0.1031)))
}
DEFAULT_MODEL = {"parkinsons": "parkinsons-risk-demo-v1"}


def model_file(model_id: str) -> Path | None:
    path = MODELS_DIR / f"{model_id}.tflite"
    return path if model_id in CATALOG and path.is_file() else None


@lru_cache
def file_facts(path: Path, modified: float) -> tuple[int, str]:
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def model_entry(model_id: str) -> dict | None:
    """The model as GET /v1/me/models lists it, or None when its file isn't here."""
    path = model_file(model_id)
    if path is None:
        return None
    size, sha = file_facts(path, path.stat().st_mtime)
    return {**CATALOG[model_id], "file": f"/v1/me/models/{model_id}/file", "sha256": sha, "size_bytes": size}


def assigned_model_id(enrollment: Enrollment) -> str | None:
    """The model this patient gets: the one set from /dev, else their pack's default."""
    if enrollment.model_id is not None:
        return enrollment.model_id or None  # "" means no model
    for condition in enrollment.patient.conditions:
        if condition in DEFAULT_MODEL:
            return DEFAULT_MODEL[condition]
    return None
