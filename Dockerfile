# Packages the API for Cloud Run, and the jobs that run from the same image (docs/DEPLOY.md):
# scripts/score_hours.py hourly; scripts/check_drift.py, scripts/compute_model_metrics.py and
# scripts/end_and_purge.py nightly; alembic upgrade head before each new version. Not needed on a laptop.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

# No model here: the inference engine (MLModel's own service) loads and runs it, and the API asks it
# (app/engine.py). So no PyTorch, pandas or scikit-learn either.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY packs ./packs
COPY alembic.ini ./
COPY migrations ./migrations
# The jobs only: the rest of scripts/ is dev tools (.dockerignore).
COPY scripts/score_hours.py scripts/check_drift.py scripts/compute_model_metrics.py scripts/end_and_purge.py ./scripts/

# Cloud Run tells the container which port to use in $PORT
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}
