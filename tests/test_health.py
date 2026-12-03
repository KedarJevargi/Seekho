"""Smoke tests for application startup and health endpoint."""

from fastapi.testclient import TestClient

from backend.main import app


def test_health_endpoint():
    """Verify GET /api/health returns 200 OK and supported topics."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert len(data["supported_topics"]) == 3
