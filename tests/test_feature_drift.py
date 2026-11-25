"""The wrist features' shift from training, shown nightly (app/scoring/drift.py check_features)."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.models import ModelMetric, WristHour
from app.phone_models import WRIST_FEATURES
from app.scoring import drift

NIGHT = datetime(2026, 11, 10, tzinfo=UTC)
TRAINED = {"mean": 0.10, "std": 0.02}
RELEASED = SimpleNamespace(model_id="parkinsons-risk-v1", stats={"features": {"move_mean": TRAINED}})


@pytest.fixture
def five_patients(db):
    from tests.test_patient_app import make_patient
    return [make_patient(db, conditions=["parkinsons"])[0] for _ in range(5)]


def store_hours(db, patients, move_mean, per_patient=48, status="ok", worn=True, first=0):
    for patient in patients:
        for h in range(per_patient):
            db.add(WristHour(
                patient_id=patient.id, hour_start=NIGHT + timedelta(minutes=first + h), wrist="left", chunk_count=1,
                valid_seconds=3600, worn_seconds=3600, worn=worn, n_gaps=0, n_clipped=0, status=status,
                feature_spec_version=1, **{name: move_mean for name in WRIST_FEATURES}))
    db.commit()


def shifts(db):
    return {m.name: m for m in db.scalars(select(ModelMetric).where(ModelMetric.night == NIGHT.date()))}


def test_a_moved_mean_is_in_training_standard_deviations(db, five_patients):
    store_hours(db, five_patients, move_mean=0.13)                      # 1.5 SDs above training's 0.10
    drift.check_features(db, RELEASED, NIGHT.date())
    row = shifts(db)["shift_move_mean"]
    assert row.value == pytest.approx(1.5) and row.count == 240 and row.details["patients"] == 5
    assert set(shifts(db)) == {"shift_move_mean"}                       # only features the bundle has stats for


def test_too_few_hours_or_patients_gives_no_value(db, five_patients):
    store_hours(db, five_patients[:4], move_mean=0.13)                  # 4 patients, 192 hours
    drift.check_features(db, RELEASED, NIGHT.date())
    row = shifts(db)["shift_move_mean"]
    assert row.value is None and row.count == 192


def test_hours_not_worn_or_without_features_are_left_out(db, five_patients):
    store_hours(db, five_patients, move_mean=0.13, worn=False)
    store_hours(db, five_patients, move_mean=None, status="insufficient_data", first=100)
    drift.check_features(db, RELEASED, NIGHT.date())
    assert shifts(db) == {}


def test_running_a_night_again_replaces_its_shifts(db, five_patients):
    store_hours(db, five_patients, move_mean=0.13)
    drift.check_features(db, RELEASED, NIGHT.date())
    drift.check_features(db, RELEASED, NIGHT.date())
    assert len(shifts(db)) == 1


def test_a_bundle_without_feature_statistics_writes_nothing(db, five_patients):
    store_hours(db, five_patients, move_mean=0.13)
    assert drift.check_features(db, SimpleNamespace(model_id="m", stats={}), NIGHT.date()) == []
