"""Add the demo phone models to the model registry (the model_versions table).

Copy the .tflite files into the models folder first (see the README). Run it
again after reset_db. Models already registered are left as they are.

Usage:
    python -m scripts.seed_models
"""
from app.db import SessionLocal
from app.phone_models import DEMO_MODELS, MODELS_DIR, register_model

# DEMO_MODELS (app/phone_models.py) gives each model's starting status: v1
# active for every patient, v2 a candidate no phone gets until a canary starts
# (or /dev sets it for one patient). register_model leaves a registered model as
# it is, so running this again never undoes a rollout made since.
with SessionLocal() as db:
    for entry, status, rollout_percent in DEMO_MODELS:
        model = register_model(db, entry, status, rollout_percent)
        if model is None:
            print(f"Skipped {entry['model_id']}: no {entry['model_id']}.tflite in {MODELS_DIR}")
        else:
            # Without training statistics the nightly metrics write no psi_<input>
            # drift rows for the model. scripts/make_training_stats.py makes them;
            # then run this again to load them.
            stats = "training statistics" if model.training_stats else "no training statistics, so no drift metrics"
            print(f"{model.model_id}: {model.status}, {model.rollout_percent}% of patients, {stats}")
