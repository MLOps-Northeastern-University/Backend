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

from fastapi.testclient import TestClient

from app import models  # noqa: F401  (loads the table descriptions)
from app.auth import firebase_user
from app.db import Base, SessionLocal, engine
from app.main import app


@pytest.fixture(autouse=True)
def pushes(monkeypatch):
    """Pushes are recorded, never sent to Firebase, and sent at once instead of on a thread."""
    from app import push

    sent: list[tuple[str, str, str]] = []

    class Now:
        def submit(self, fn, *args):
            fn(*args)

    monkeypatch.setattr(push, "_pool", Now())
    monkeypatch.setattr(push, "deliver", lambda enrollment_id, token, kind: sent.append((enrollment_id, token, kind)))
    return sent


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
