"""MLModel's movement and tremor features for one hour of one wrist, feature
spec 3 (MLModel Data_Pipeline/scripts/features.py, compute_hour_features).

The maths is copied, as the Android app copies it: the API doesn't install the
pipeline. The settings are MLModel's config/pipeline.yaml. tests/test_wrist_features.py
checks the results against MLModel's own code (tests/data/wrist_features_golden.json,
made by scripts/make_wrist_features_golden.py), so change both together.

    1. Clip to the sensor's range, magnitude per sample: sqrt(x^2 + y^2 + z^2)
    2. Band-pass the magnitude: 0.1-3 Hz everyday movement (also removes
       gravity), 4-8 Hz tremor
    3. Absolute value, then average per 1-second epoch
    4. Summarise the hour: mean, variability, peak, time still, tremor ratio
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

FEATURE_SPEC_VERSION = 3
FEATURE_NAMES = [
    "move_mean", "move_std", "move_p95", "still_fraction",
    "tremor_mean", "tremor_p95", "tremor_ratio",
]

# MLModel's config/pipeline.yaml, features section
RATE_HZ = 100
MOVEMENT_BAND_HZ = (0.1, 3.0)
TREMOR_BAND_HZ = (4.0, 8.0)
FILTER_ORDER = 4
EPOCH_SECONDS = 1
STILL_G = 0.01
ACCEL_RANGE_G = (-8.0, 8.0)
MAX_SAMPLE_GAP_SECONDS = 0.05
MIN_VALID_SECONDS = 60

EPOCH = RATE_HZ * EPOCH_SECONDS
# sosfiltfilt pads each end with this many samples, and needs more than that
FILTER_PAD = 27


def bandpass(signal, low, high, fs=RATE_HZ, order=FILTER_ORDER):
    """Zero-phase Butterworth band-pass filter."""
    sos = butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def clipped_samples(xyz: np.ndarray) -> int:
    """How many samples (rows of x, y, z in g) are outside the sensor's range."""
    lo, hi = ACCEL_RANGE_G
    return int(((xyz < lo) | (xyz > hi)).any(axis=1).sum())


def magnitude(xyz: np.ndarray) -> np.ndarray:
    """Each sample's size in g, with every axis first clipped to the sensor's
    range as the pipeline does. The size is the same however the watch is
    turned on the wrist, so the features don't depend on how it was put on."""
    return np.sqrt((np.clip(xyz, *ACCEL_RANGE_G) ** 2).sum(axis=1))


def epoch_means(signal: np.ndarray) -> np.ndarray:
    """The average of each whole epoch. A part epoch at the end is left out."""
    n = len(signal) // EPOCH
    return signal[: n * EPOCH].reshape(n, EPOCH).mean(axis=1)


def hour_features(xyz: np.ndarray) -> dict | None:
    """The 7 features of one hour of samples (rows of x, y, z in g, at RATE_HZ),
    joined end to end and filtered at once, as the pipeline does. None with less
    than MIN_VALID_SECONDS of samples. tremor_ratio is None if movement is exactly 0."""
    if len(xyz) < RATE_HZ * MIN_VALID_SECONDS:
        return None
    # One magnitude, two bands: 0.1-3 Hz is everyday movement (walking, reaching),
    # 4-8 Hz is where Parkinson's tremor sits. Both end up as one value per second.
    mag = magnitude(xyz)
    move = epoch_means(np.abs(bandpass(mag, *MOVEMENT_BAND_HZ)))
    tremor = epoch_means(np.abs(bandpass(mag, *TREMOR_BAND_HZ)))

    move_mean = float(move.mean())
    tremor_mean = float(tremor.mean())
    # still_fraction is the share of seconds under STILL_G of movement.
    # tremor_ratio is tremor against everyday movement: high when the 4-8 Hz band
    # is busy and the rest is quiet, as with a tremor at rest.
    return {
        "move_mean": move_mean,
        "move_std": float(move.std()),
        "move_p95": float(np.percentile(move, 95)),
        "still_fraction": float((move < STILL_G).mean()),
        "tremor_mean": tremor_mean,
        "tremor_p95": float(np.percentile(tremor, 95)),
        "tremor_ratio": tremor_mean / move_mean if move_mean > 0 else None,
    }


def still_epochs(xyz: np.ndarray) -> np.ndarray:
    """For each whole epoch of one unbroken stretch of samples, whether it was
    still (movement under STILL_G), for the not-worn check. Not in MLModel,
    which tells non-wear from the watch's temperature."""
    # app/wrist_hours.py calls this once per stored chunk, not on the joined hour,
    # so a gap between chunks is never filtered into a still stretch. A stretch
    # this short can't be filtered and has no whole epoch anyway.
    if len(xyz) <= FILTER_PAD:
        return np.zeros(len(xyz) // EPOCH, dtype=bool)
    move = epoch_means(np.abs(bandpass(magnitude(xyz), *MOVEMENT_BAND_HZ)))
    return move < STILL_G
