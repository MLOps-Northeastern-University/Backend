"""Which Firebase project the Backend connects to.

On Cloud Run there's no key file, so without FIREBASE_PROJECT_ID Firebase would take the
service's own project and refuse every sign-in from the real one. These tests never call Firebase.
"""

import firebase_admin
import pytest

from app import firebase
from app.config import settings


@pytest.fixture
def started(monkeypatch):
    """What init_firebase would start Firebase with, instead of starting it."""
    calls = []

    def no_app():
        raise ValueError("no app yet")

    monkeypatch.setattr(firebase_admin, "get_app", no_app)
    monkeypatch.setattr(firebase_admin, "initialize_app", lambda key=None, options=None: calls.append((key, options)))
    monkeypatch.setattr(settings, "firebase_credentials", None)
    return calls


def test_cloud_run_connects_to_the_named_project(started, monkeypatch):
    monkeypatch.setattr(settings, "firebase_project_id", "mednova-dhruv")

    firebase.init_firebase()

    # No key file: the service's own identity, in the Firebase project named
    assert started == [(None, {"projectId": "mednova-dhruv"})]


def test_without_the_setting_firebase_picks_the_project_itself(started, monkeypatch):
    monkeypatch.setattr(settings, "firebase_project_id", None)

    firebase.init_firebase()

    assert started == [(None, None)]


def test_firebase_is_started_once(monkeypatch):
    starts = []
    monkeypatch.setattr(firebase_admin, "get_app", lambda: object())   # already started
    monkeypatch.setattr(firebase_admin, "initialize_app", lambda *args, **kwargs: starts.append(args))

    firebase.init_firebase()

    assert starts == []
