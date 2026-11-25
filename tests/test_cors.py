"""Browser rules (CORS): only the care portal's listed address may call the API
from a web page. tests/conftest.py sets CORS_ORIGINS to the portal's local address."""
import pytest
from pydantic import ValidationError

from app.config import Settings

PORTAL = "http://localhost:5173"


def preflight(client, origin, method="GET", headers="authorization"):
    """What the browser asks before a cross-site call with a sign-in token."""
    return client.options(
        "/v1/staff/patients",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": headers,
        },
    )


def test_portal_preflight_is_allowed(client):
    response = preflight(client, PORTAL)

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == PORTAL
    assert "authorization" in response.headers["access-control-allow-headers"].lower()
    assert "GET" in response.headers["access-control-allow-methods"]


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_portal_preflight_allows_the_methods_it_uses(client, method):
    response = preflight(client, PORTAL, method=method, headers="authorization, content-type")

    assert response.status_code == 200
    assert method in response.headers["access-control-allow-methods"]


def test_other_website_preflight_is_refused(client):
    response = preflight(client, "https://evil.example")

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_lookalike_address_is_refused(client):
    # Same host on another port, and another scheme: neither is the portal
    for origin in ["http://localhost:5174", "https://localhost:5173"]:
        assert "access-control-allow-origin" not in preflight(client, origin).headers


def test_portal_response_carries_the_allow_header(client):
    # A real call (not signed in) still tells the browser the portal may read the answer,
    # so the portal can show "please sign in" instead of a network error
    response = client.get("/v1/staff/patients", headers={"Origin": PORTAL})

    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == PORTAL


def test_other_website_response_has_no_allow_header(client):
    response = client.get("/healthz", headers={"Origin": "https://evil.example"})

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_cookies_are_not_allowed(client):
    # Sign-in is a bearer token, never a cookie
    assert "access-control-allow-credentials" not in preflight(client, PORTAL).headers


def test_calls_without_origin_are_unaffected(client):
    # The phone isn't a browser and sends no Origin
    response = client.get("/healthz")

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


# ---------- The CORS_ORIGINS setting ----------

def make_settings(origins):
    return Settings(database_url="postgresql+psycopg://x:y@localhost/z", secret_key="k", cors_origins=origins)


def test_setting_defaults_to_no_browser_access(monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    assert Settings(database_url="postgresql+psycopg://x:y@localhost/z", secret_key="k", _env_file=None).cors_origins == []


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5173", "https://portal.mednova-hospital.org", "https://careportal-abc123-uc.a.run.app"],
)
def test_setting_accepts_scheme_and_host(origin):
    assert make_settings([origin]).cors_origins == [origin]


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "http://localhost:5173/",  # trailing slash: the browser never sends one
        "https://portal.example.org/app",  # path
        "portal.example.org",  # no scheme
        "ftp://portal.example.org",
        "https://portal.example.org?x=1",
        "https://user@portal.example.org",
        "https://",
    ],
)
def test_setting_refuses_addresses_the_browser_would_never_send(origin):
    with pytest.raises(ValidationError):
        make_settings([origin])
