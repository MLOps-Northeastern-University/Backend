# Packages the API for Cloud Run, and the scoring jobs (scripts/score_hours.py hourly,
# scripts/check_drift.py nightly) that run from the same image. Not needed for running on a laptop.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

COPY requirements.txt requirements-scoring.txt ./
# PyTorch's CPU build first: the default Linux build pulls in GBs of CUDA, and scoring runs on CPU.
RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt -r requirements-scoring.txt

# The MLModel repo at the ref it was built with: scoring runs its pipelines' own code
# (app/scoring/pipelines.py). The repo is public, so no credential is needed.
ARG MLMODEL_REF=main
RUN python -c "import io, sys, tarfile, urllib.request; \
url = 'https://github.com/MLOps-Northeastern-University/MLModel/archive/' + sys.argv[1] + '.tar.gz'; \
tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())).extractall('/opt', filter='data')" "${MLMODEL_REF}" \
    && mv /opt/MLModel-* /opt/mlmodel
ENV MLMODEL_DIR=/opt/mlmodel \
    SCORING_CACHE_DIR=/tmp/scoring-cache

COPY app ./app
COPY packs ./packs
# The scoring jobs only: the rest of scripts/ is dev tools (.dockerignore).
COPY scripts/score_hours.py scripts/check_drift.py ./scripts/

# Cloud Run tells the container which port to use in $PORT
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}
