from fastapi import FastAPI

from app.routers import patient_app, staff_portal

app = FastAPI(title="MedNova API", version="0.2.0")
app.include_router(patient_app.router)
app.include_router(staff_portal.router)


@app.get("/healthz", tags=["System"])
def health_check():
    """Answers 'is the API running?' for Cloud Run and for us."""
    return {"status": "ok"}
