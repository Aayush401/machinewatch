import pytest
from fastapi.testclient import TestClient

from mw_api.config import Settings
from mw_api.main import create_app


@pytest.mark.unit
def test_health() -> None:
    client = TestClient(create_app(Settings(database_url=None)))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
