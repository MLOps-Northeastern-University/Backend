"""The released version: what the registry's active.json names, read without loading the model.

The inference engine loads and runs the model (MLModel Model_Pipeline/serving/); the Backend only
needs to know which version is out, and its stats.json for the nightly drift check (drift.py):
the training data's P(OFF) spread and wrist features.

The registry (settings.model_registry, a folder or gs://bucket) holds <family>/active.json and each
release's <family>/v<N>/manifest.json and stats.json.

    release = active_release()     # cached per version
    release.model_id, release.stats
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from app.config import settings


class ReleaseError(RuntimeError):
    """The registry has no active version, or its manifest can't be read."""


@dataclass(frozen=True)
class Release:
    version: int
    model_id: str          # e.g. parkinsons-risk-v1, as the engine stores with each prediction
    candidate: str         # the family that trained it: window_logistic, motor_causal_transformer, ...
    stats: dict = field(default_factory=dict, hash=False)   # stats.json: the drift references


def read_text(location: str) -> str:
    if location.startswith("gs://"):
        from google.cloud import storage

        bucket, _, path = location.removeprefix("gs://").partition("/")
        return storage.Client().bucket(bucket).blob(path).download_as_text()
    return Path(location).read_text(encoding="utf-8")


def _join(*parts: str) -> str:
    return "/".join(p.strip("/") if i else p.rstrip("/") for i, p in enumerate(parts))


def active_version() -> int:
    """The version the registry's active.json names."""
    location = _join(settings.model_registry, settings.model_family, "active.json")
    try:
        return int(json.loads(read_text(location))["version"])
    except Exception as exc:          # missing (a folder or GCS raises its own), unreadable, or no version
        raise ReleaseError(f"no active version at {location}: {exc}") from exc


def active_release() -> Release:
    return _release(active_version())


@lru_cache(maxsize=4)
def _release(version: int) -> Release:
    folder = _join(settings.model_registry, settings.model_family, f"v{version}")
    try:
        manifest = json.loads(read_text(_join(folder, "manifest.json")))
    except Exception as exc:
        raise ReleaseError(f"v{version}'s manifest can't be read: {exc}") from exc
    try:
        stats = json.loads(read_text(_join(folder, "stats.json")))
    except Exception:                 # an older release without it: drift isn't checked (drift.py says so)
        stats = {}
    return Release(version=version, model_id=manifest.get("model_id") or f"{settings.model_family}-v{version}",
                   candidate=manifest.get("candidate", ""), stats=stats)


# ---- every version, for the admin area's Releases ---------------------------------------------

def read_json(location: str) -> dict | None:
    """A JSON file from the registry, or None when it isn't there or can't be read."""
    try:
        return json.loads(read_text(location))
    except Exception:
        return None


def registry_versions() -> list[int]:
    """The version numbers with a folder (v<N>/) in the registry, oldest first."""
    family = _join(settings.model_registry, settings.model_family)
    names: set[str] = set()
    if family.startswith("gs://"):
        from google.cloud import storage

        bucket, _, prefix = family.removeprefix("gs://").partition("/")
        blobs = storage.Client().list_blobs(bucket, prefix=prefix.rstrip("/") + "/", delimiter="/")
        list(blobs)                                   # the prefixes fill in as the pages are read
        names = {p.rstrip("/").rsplit("/", 1)[-1] for p in blobs.prefixes}
    elif Path(family).is_dir():
        names = {p.name for p in Path(family).iterdir() if p.is_dir()}
    return sorted(int(n[1:]) for n in names if n.startswith("v") and n[1:].isdigit())


def version_files(version: int) -> dict:
    """A version's manifest, metrics and bias report, each None when the release has none."""
    folder = _join(settings.model_registry, settings.model_family, f"v{version}")
    return {name: read_json(_join(folder, f"{name}.json")) for name in ("manifest", "metrics", "bias", "stats")}
