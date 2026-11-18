"""Scoring each patient's hours with the released model, on the server.

The model is whatever the model registry's active.json names (bundle.py), so a new release is
picked up with no change here. Any model family scores: each saved model lists the inputs it
needs (windows, events, patients, features), and inputs.py builds those from this database the way
the data pipeline built them for training, with the pipelines' own code (pipelines.py). score.py
scores the hours not scored yet and stores them as predictions with source "server".

    pipelines.py   the MLModel pipelines' code, from its checkout (settings.mlmodel_dir)
    bundle.py      the active version: fetched from the registry, checked, loaded
    inputs.py      one patient's inputs, from their watch chunks, doses, check-ins and record
    score.py       score the hours not scored yet, for every patient
    outputs.py     what a stored prediction says: P(OFF), P(asleep), P(any tremor)
    drift.py       the nightly prediction-drift check, and the report that asks for a retrain

    python -m scripts.score_hours      # hourly (Cloud Scheduler), or by hand
    python -m scripts.check_drift      # nightly
"""
