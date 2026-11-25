"""The released model: the version the registry's active.json names, fetched, checked and loaded.

The registry (settings.model_registry, a folder or gs://bucket) holds the model pipeline's
releases: <family>/v<N>/ (manifest.json, model/, stats.json, ...) and <family>/active.json. The
bundle is copied into settings.scoring_cache_dir once per version, its model folder's SHA-256 is
checked against the manifest's, and it's loaded with the model pipeline's own code. harnet10's
weights come from settings.harnet_dir the same way; the model refuses other weights than the
ones it was trained with.

    released = active_model()      # cached per version: a new release is picked up on the next call
    released.needs                 # the inputs to build (inputs.py)
    released.model.predict(dataset)
"""

import json
import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.scoring.pipelines import use_pipelines


class BundleError(RuntimeError):
    """The registry has no active version, or its bundle doesn't match its manifest."""


@dataclass
class ReleasedModel:
    version: int
    model_id: str          # e.g. parkinsons-risk-v1, stored with each prediction
    candidate: str         # the family that trained it: window_logistic, motor_causal_transformer, ...
    model: object          # a model_pipeline Model
    stats: dict            # stats.json: the training data's statistics, and the drift reference

    @property
    def needs(self) -> tuple[str, ...]:
        return tuple(self.model.needs)


# ---- the registry: a folder or a GCS bucket ----------------------------------------------------

def _is_gcs(location: str) -> bool:
    return location.startswith("gs://")


def _split(location: str) -> tuple[str, str]:
    bucket, _, prefix = location.removeprefix("gs://").partition("/")
    return bucket, prefix


def read_text(location: str) -> str:
    if _is_gcs(location):
        from google.cloud import storage

        bucket, path = _split(location)
        return storage.Client().bucket(bucket).blob(path).download_as_text()
    return Path(location).read_text(encoding="utf-8")


def copy_folder(location: str, target: Path) -> None:
    """Copy a folder (local, or a gs:// prefix) into target, which is replaced."""
    tmp = target.with_name(target.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    if _is_gcs(location):
        from google.cloud import storage

        bucket, prefix = _split(location.rstrip("/") + "/")
        for blob in storage.Client().list_blobs(bucket, prefix=prefix):
            if blob.name.endswith("/"):
                continue
            path = tmp / blob.name[len(prefix):]
            path.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(path)
    else:
        shutil.copytree(location, tmp)
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)


def _join(*parts: str) -> str:
    return "/".join(p.strip("/") if i else p.rstrip("/") for i, p in enumerate(parts))


# ---- the active version ------------------------------------------------------------------------

def active_version() -> int:
    """The version the registry's active.json names."""
    location = _join(settings.model_registry, settings.model_family, "active.json")
    try:
        return int(json.loads(read_text(location))["version"])
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise BundleError(f"no active version at {location}: {exc}") from exc


def active_model() -> ReleasedModel:
    """The active version, loaded (each version once per process)."""
    return _load(active_version())


@lru_cache(maxsize=2)
def _load(version: int) -> ReleasedModel:
    use_pipelines()
    from model_pipeline.models import registry
    from model_pipeline.steps.export import folder_sha256

    cache = Path(settings.scoring_cache_dir).resolve()
    folder = cache / settings.model_family / f"v{version}"
    if not (folder / "manifest.json").is_file():
        copy_folder(_join(settings.model_registry, settings.model_family, f"v{version}"), folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if folder_sha256(folder / "model") != manifest.get("model_sha256"):
        raise BundleError(f"v{version}'s model folder doesn't match its manifest's SHA-256: not scoring with it")

    _use_harnet(cache)
    stats_path = folder / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    return ReleasedModel(version=version, model_id=manifest["model_id"], candidate=manifest.get("candidate", ""),
                         model=registry.load(folder / "model"), stats=stats)


def _use_harnet(cache: Path) -> None:
    """harnet10's weights and its feature cache on this machine, where the model pipeline looks."""
    hub = cache / "harnet10"
    if not (hub / "model_check_point" / "mtl_best.mdl").is_file():     # the model pipeline's harnet.WEIGHTS
        copy_folder(settings.harnet_dir, hub)
    os.environ["MODEL_HARNET_HUB"] = str(hub)
    os.environ.setdefault("MODEL_FEATURE_CACHE", str(cache / "features"))
