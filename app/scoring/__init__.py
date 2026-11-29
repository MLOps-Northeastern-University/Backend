"""Scoring each patient's hours with the released model: through the inference engine.

The engine (MLModel Model_Pipeline/serving/, app/engine.py's client) loads whatever the model
registry's active.json names and scores from the copy of the watch chunks (app/chunk_copies.py).
Here the Backend decides which hours to ask for, and when, and stores what comes back:

    engine_scores.py   the hours without a final score, scored and stored as server predictions
    pace.py            how often each patient is scored (1 to 60 minutes; Live mode is 1)
    release.py         which version is out, and its stats.json, for the drift check
    drift.py           the nightly prediction-drift check, and the report that asks for a retrain

    POST /internal/scoring/dispatch    once a minute (Cloud Scheduler): the patients due (app/routers/internal.py)
    python -m scripts.score_hours      hourly backstop, for any hour the dispatch missed
    python -m scripts.check_drift      nightly
"""
