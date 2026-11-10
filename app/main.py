import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import patient_app, staff_live, staff_portal

log = logging.getLogger("uvicorn.error")

app = FastAPI(title="MedNova API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "If-None-Match"],
)
app.include_router(patient_app.router)
app.include_router(staff_portal.router)
app.include_router(staff_live.router)

if settings.dev_auth:
    log.warning("DEV_AUTH is on: tokens starting with 'dev-' sign in without Firebase. Laptop only.")

if settings.dev_tools:
    from app.routers import dev_tools

    log.warning("DEV_TOOLS is on: /dev has no sign-in. Laptop only.")
    app.include_router(dev_tools.router)


@app.get("/healthz", tags=["System"])
def health_check():
    """Answers 'is the API running?' for Cloud Run and for us."""
    return {"status": "ok"}
