"""Shared setup for all tests.

Tests use their own empty database (TEST_DATABASE_URL), wiped before every
test, so they never touch your normal development data. Firebase is not
called: each test says who is "signed in" with the sign_in fixture.
"""
import os

import pytest

test_database_url = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://mednova:mednova_dev@localhost:5432/mednova_test",
)

if not test_database_url:
    pytest.exit(
        "Set TEST_DATABASE_URL to an empty test database first (see README).",
        returncode=1,
    )
os.environ["DATABASE_URL"] = test_database_url
os.environ.setdefault("SECRET_KEY", "test-only-secret-key")
# The care portal's local address, so tests/test_cors.py can check the browser rules
os.environ["CORS_ORIGINS"] = '["http://localhost:5173"]'
# Staff accounts in the database only, and no pushes: tests never call Firebase
os.environ["STAFF_DIRECTORY"] = "local"
os.environ["PUSH_ENABLED"] = "false"

from fastapi.testclient import TestClient

from app import models  # noqa: F401  (loads the table descriptions)
from app.auth import firebase_user
from app.db import Base, SessionLocal, engine
from app.main import app


@pytest.fixture(autouse=True)
def no_clinic_from_env(monkeypatch):
    """The laptop's .env may name a clinic; tests start with none, and set one when they need it."""
    from app.config import settings

    for name in ("clinic_name", "clinic_phone", "clinic_hours"):
        monkeypatch.setattr(settings, name, None)


@pytest.fixture(autouse=True)
def fresh_database():
    """Every test starts with empty tables."""
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def sign_in():
    """Pretend a Firebase user is signed in, instead of calling Firebase."""

    def _sign_in(user: dict):
        app.dependency_overrides[firebase_user] = lambda: user

    return _sign_in


@pytest.fixture
def patient_user():
    return {
        "uid": "patient-uid-1",
        "email": "patient@example.com",
        "firebase": {"sign_in_provider": "google.com"},
    }


@pytest.fixture
def other_patient_user():
    return {
        "uid": "patient-uid-2",
        "email": "another.patient@example.com",
        "firebase": {"sign_in_provider": "password"},
    }


@pytest.fixture
def nurse_user():
    return {
        "uid": "nurse-uid-1",
        "email": "nurse.test@mednova-hospital.org",
        "role": "nurse",
        "firebase": {"sign_in_provider": "password"},
    }


@pytest.fixture
def dev_auth(monkeypatch):
    """Sign in with DEV_AUTH tokens: "dev-staff:<email>" for staff (nurse.*, admin.*, else a
    doctor) and "dev-<anything>" for a phone."""
    from app.config import settings

    monkeypatch.setattr(settings, "dev_auth", True)


@pytest.fixture
def pushes(monkeypatch):
    """Turn pushes on, and collect what would be sent instead of calling Firebase."""
    from app import push
    from app.config import settings

    sent = []
    monkeypatch.setattr(settings, "push_enabled", True)
    monkeypatch.setattr(push, "deliver", lambda token, push_type: sent.append((token, push_type)))
    return sent
