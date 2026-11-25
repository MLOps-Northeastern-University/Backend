import pytest


# /health for Cloud Run, which answers /healthz itself; /healthz for laptops.
@pytest.mark.parametrize("path", ["/health", "/healthz"])
def test_health_check(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
