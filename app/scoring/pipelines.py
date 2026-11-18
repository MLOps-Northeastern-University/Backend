"""The MLModel pipelines' code, imported from its checkout, so a model scores as it was trained.

The Backend doesn't copy the preprocessing or the model: it imports model_pipeline (load a saved
model, predict) and data_pipeline (cut the watch's samples into windows, orient them, LEDD) from
the MLModel repo at settings.mlmodel_dir. The Docker image has the commit it was built with; on a
laptop it's the checkout next to this one.
"""

import sys
from functools import lru_cache
from pathlib import Path

from app.config import settings


class PipelinesMissing(RuntimeError):
    """The MLModel checkout isn't at settings.mlmodel_dir."""


def mlmodel_dir() -> Path:
    return Path(settings.mlmodel_dir).resolve()


def use_pipelines() -> None:
    """Put both pipelines' packages on the import path (once)."""
    root = mlmodel_dir()
    if not (root / "Model_Pipeline" / "model_pipeline").is_dir():
        raise PipelinesMissing(f"no MLModel checkout at {root} (MLMODEL_DIR)")
    for folder in (root / "Model_Pipeline", root / "Data_Pipeline"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


@lru_cache
def data_config() -> dict:
    """The data pipeline's config: the window cut, wear and orientation rules, the LEDD table."""
    use_pipelines()
    from data_pipeline.utils import load_config

    return load_config(mlmodel_dir() / "Data_Pipeline" / "config" / "pipeline.yaml")
