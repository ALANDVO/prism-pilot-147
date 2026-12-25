"""Test the health check endpoint."""
import pytest
from fastapi.testclient import TestClient
from server import app


def test_health_endpoint():
    """GET /health returns 200 with status ok."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "prism-pilot-147"


if __name__ == "__main__":
    test_health_endpoint()
    print("Health test passed!")
