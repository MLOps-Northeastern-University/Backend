import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import (
    admin,
    assistant,
    internal,
    monitoring,
    patient_app,
    staff_appointments,
    staff_care,
    staff_live,
    staff_portal,
    visits,
)

log = logging.getLogger("uvicorn.error")

app = FastAPI(title="MedNova API", version="0.4.0")

# Lets the care portal, a web page on another address, call the API from the
# browser. Only the listed addresses are allowed. Sign-in is a bearer token in
# the Authorization header, not a cookie, so credentials stay off. The phone
# isn't a browser and is unaffected. If-None-Match: the portal's live refresh
# asks whether anything changed.
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "If-None-Match"],
        max_age=600,
    )
app.include_router(patient_app.router)
app.include_router(staff_portal.router)
app.include_router(staff_live.router)
app.include_router(staff_appointments.router)
app.include_router(staff_care.router)
app.include_router(visits.router)
app.include_router(assistant.router)
app.include_router(admin.router)
app.include_router(monitoring.router)
app.include_router(internal.router)

if settings.dev_auth:
    log.warning("DEV_AUTH is on: tokens starting with 'dev-' sign in without Firebase. Laptop only.")

if settings.dev_tools:
    from app.routers import dev_tools

    log.warning("DEV_TOOLS is on: /dev has no sign-in. Laptop only.")
    app.include_router(dev_tools.router)


# /health is the one to call on Cloud Run: Google's front end answers /healthz itself, with a 404,
# before the request reaches the container. /healthz stays for laptops and the tests, and for the
# care portal's generated client, which names it.
@app.get("/health", tags=["System"])
@app.get("/healthz", tags=["System"])
def health_check():
    """Answers 'is the API running?' for Cloud Run and for us."""
    return {"status": "ok"}
