"""The API's copy of MLModel's feature maths against MLModel's own code."""
import json
from pathlib import Path

import numpy as np
import pytest

from app.wrist_features import FEATURE_NAMES, bandpass, clipped_samples, hour_features, still_epochs

# What MLModel's own compute_hour_features returned for the signals below, written by
# scripts/make_wrist_features_golden.py. The API can't import the pipeline, so app/wrist_features.py is a
# copy of its maths. If the two drift apart, the server's wrist hours would feed the models inputs unlike
# the ones they were trained on. When MLModel's feature code changes, regenerate this file with it.
GOLDEN = json.loads((Path(__file__).parent / "data" / "wrist_features_golden.json").read_text())


def signal(kind: str, seconds: int) -> np.ndarray:
    """The same formulas as scripts/make_wrist_features_golden.py, as rows of x, y, z in g."""
    t = np.arange(seconds * 100) / 100.0
    if kind == "still":
        return np.column_stack([0.001 * np.sin(2 * np.pi * 0.01 * t), 0.002 * np.cos(2 * np.pi * 0.02 * t), 1.0 + 0 * t])
    env = 0.5 + 0.5 * np.sin(2 * np.pi * t / 600.0)
    walking = t % 300 < 120
    x = 0.30 * np.sin(2 * np.pi * 0.9 * t) * walking + 0.06 * env * np.sin(2 * np.pi * 5.2 * t) + 0.2 * np.sin(2 * np.pi * t / 97.0)
    y = 0.15 * np.sin(2 * np.pi * 1.7 * t + 0.4) + 0.04 * env * np.sin(2 * np.pi * 5.2 * t + 1.1) + 0.3 * np.cos(2 * np.pi * t / 131.0)
    z = 0.9 + 0.25 * np.sin(2 * np.pi * 1.8 * t) * walking + 0.02 * np.sin(2 * np.pi * 7.5 * t)
    if kind == "clipped":
        x = x + 9.0 * (np.abs(t - 30.0) < 0.5)
    return np.column_stack([x, y, z])


# Four cases: a full hour of walking bursts with a 5.2 Hz tremor, ten minutes of the same (so nothing
# assumes a whole hour), lying still (movement near 0 and still_fraction 1), and a 9 g spike of about a
# second, past the sensor's 8 g range, which checks the clipping before the magnitude and n_clipped.
@pytest.mark.parametrize("case", GOLDEN["cases"], ids=[c["signal"] for c in GOLDEN["cases"]])
def test_features_match_mlmodel(case):
    xyz = signal(case["signal"], case["seconds"])
    expected = case["features"]

    features = hour_features(xyz)

    # 1e-8 g is far below anything the model can see (still is under 0.01 g)
    assert features == {name: pytest.approx(expected[name], rel=1e-6, abs=1e-8) for name in FEATURE_NAMES}
    assert clipped_samples(xyz) == expected["n_clipped"]


def test_too_little_data_has_no_features():
    """The edge of MIN_VALID_SECONDS (60 s): one second less gives no features, so the hour is marked
    insufficient_data rather than scored from a few seconds. An off-by-one in the check would show here."""
    assert hour_features(signal("still", 59)) is None
    assert hour_features(signal("still", 60)) is not None


def test_bandpass_removes_gravity():
    """A watch that isn't moving still reads 1 g of gravity. The 0.1-3 Hz movement band must take that
    steady 1 g out (here 60 s of it), or a still wrist would look like constant movement."""
    assert np.abs(bandpass(np.ones(6000), 0.1, 3.0)).max() < 1e-6


# still_epochs is the API's own, for the not-worn check, so no golden case covers it. Lying still gives one
# still epoch per second and moving gives none. 0.2 s is 20 samples, fewer than sosfiltfilt's padding
# (FILTER_PAD), so it must return no epochs instead of raising on a very short stretch.
def test_still_epochs():
    still = still_epochs(signal("still", 30))
    moving = still_epochs(signal("hour", 30))

    assert len(still) == 30 and still.all()
    assert not moving.any()
    assert len(still_epochs(signal("still", 0.2))) == 0
