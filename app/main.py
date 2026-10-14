from fastapi import FastAPI

from app.routers import patient_app

app = FastAPI(title="MedNova API", version="0.1.0")
app.include_router(patient_app.router)


@app.get("/healthz", tags=["System"])
def health_check():
    """Answers 'is the API running?' for Cloud Run and for us."""
    return {"status": "ok"}
