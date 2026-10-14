# Packages the API for Cloud Run. Not needed for running on a laptop.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY packs ./packs

# Cloud Run tells the container which port to use in $PORT
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}
