"""Write tests/data/wrist_features_golden.json: what MLModel's own feature code
returns for fixed test signals, so tests/test_wrist_features.py can check the
API's copy of the maths (app/wrist_features.py) against it.

It imports MLModel's Data_Pipeline/scripts/features.py unchanged from a copy
(its logging setup is replaced by a plain logger, so nothing is written into
that repo) and reads its config/pipeline.yaml. The signals are formulas, the
same as in the Android app's tools/make_golden_features.py, so no samples are
stored. It needs pandas and pyarrow, which the API doesn't install.

Usage (Docker, no local Python packages needed):
  docker run --rm -v /path/to/MLModel/Data_Pipeline:/mlmodel:ro -v "$PWD":/app python:3.12-slim sh -c \\
    "pip install -q numpy scipy pandas pyarrow pyyaml && python /app/scripts/make_wrist_features_golden.py /mlmodel"
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "wrist_features_golden.json"
# The 7 model inputs, and n_clipped, which the API works out on its own
# (wrist_features.clipped_samples) rather than in hour_features
NAMES = ["move_mean", "move_std", "move_p95", "still_fraction", "tremor_mean", "tremor_p95", "tremor_ratio",
         "n_clipped"]
# Each signal and its length in seconds: a whole hour, one ten-minute chunk, a
# watch lying still (for still_fraction), and two minutes with a 9 g spike, past
# the sensor's 8 g, for the clipping
CASES = [("hour", 3600), ("ten_minutes", 600), ("still", 600), ("clipped", 120)]


def load_features(pipeline_dir: Path):
    """MLModel's features module from a temporary copy, with its file logger swapped for a plain one."""
    tmp = Path(tempfile.mkdtemp())
    (tmp / "scripts" / "utils").mkdir(parents=True)
    shutil.copy(pipeline_dir / "scripts" / "features.py", tmp / "scripts")
    for name in ["scripts/__init__.py", "scripts/utils/__init__.py"]:
        (tmp / name).touch()
    (tmp / "scripts" / "utils" / "logging_setup.py").write_text(
        "import logging\n\ndef get_logger(name, log_file=None):\n    return logging.getLogger(name)\n"
    )
    # First on the path, so scripts.features below is the copy and not this
    # repo's scripts folder
    sys.path.insert(0, str(tmp))
    from scripts.features import compute_hour_features
    return compute_hour_features


def signal(kind: str, seconds: int):
    """The same formulas as tests/test_wrist_features.py and the Android app's HourFeaturesTest."""
    t = np.arange(seconds * 100) / 100.0
    if kind == "still":
        return 0.001 * np.sin(2 * np.pi * 0.01 * t), 0.002 * np.cos(2 * np.pi * 0.02 * t), 1.0 + 0 * t
    # Walking-like swings for two minutes in every five, a 5.2 Hz tremor whose
    # strength rises and falls over ten minutes, and slow turns of the wrist
    # (about 0.01 Hz, below the movement band), so each band has work to do
    env = 0.5 + 0.5 * np.sin(2 * np.pi * t / 600.0)
    walking = t % 300 < 120
    x = 0.30 * np.sin(2 * np.pi * 0.9 * t) * walking + 0.06 * env * np.sin(2 * np.pi * 5.2 * t) + 0.2 * np.sin(2 * np.pi * t / 97.0)
    y = 0.15 * np.sin(2 * np.pi * 1.7 * t + 0.4) + 0.04 * env * np.sin(2 * np.pi * 5.2 * t + 1.1) + 0.3 * np.cos(2 * np.pi * t / 131.0)
    z = 0.9 + 0.25 * np.sin(2 * np.pi * 1.8 * t) * walking + 0.02 * np.sin(2 * np.pi * 7.5 * t)
    if kind == "clipped":
        x = x + 9.0 * (np.abs(t - 30.0) < 0.5)
    return x, y, z


def main(pipeline_dir: Path):
    compute_hour_features = load_features(pipeline_dir)
    cfg = yaml.safe_load((pipeline_dir / "config" / "pipeline.yaml").read_text())
    out = {
        "source": "MLModel Data_Pipeline/scripts/features.py compute_hour_features with config/pipeline.yaml, "
                  "run unchanged on the signals in tests/test_wrist_features.py. "
                  "Regenerate with scripts/make_wrist_features_golden.py.",
        "cases": [],
    }
    for kind, seconds in CASES:
        x, y, z = signal(kind, seconds)
        f = compute_hour_features(pd.DataFrame({"Time": np.arange(len(x)) / 100.0, "X": x, "Y": y, "Z": z}), cfg)
        # MLModel gives NaN for a feature it can't work out, where the API gives
        # None; both are written as null, so the test compares like with like
        out["cases"].append({"signal": kind, "seconds": seconds,
                             "features": {k: None if np.isnan(f[k]) else float(f[k]) for k in NAMES}})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["cases"], indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "../MLModel/Data_Pipeline"))
