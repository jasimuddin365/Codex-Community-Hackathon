"""Smoke tests for the /health endpoint.

The endpoint must always return ``status="ok"`` and include a
``service`` identifier so that monitoring can tell which deployment
answered the probe.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def _client() -> TestClient:
    return TestClient(create_app())


def test_health_returns_ok_status() -> None:
    client = _client()
    response = client.get("/health")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("status") == "ok"
    assert "service" in body
    assert isinstance(body["service"], str) and body["service"]


def test_health_response_is_json() -> None:
    client = _client()
    response = client.get("/health")
    assert response.headers["content-type"].startswith("application/json")


def test_health_does_not_require_auth() -> None:
    """Anonymous probe must succeed — no headers, no cookies."""
    client = _client()
    response = client.get("/health")
    assert response.status_code == 200


def test_health_is_idempotent() -> None:
    client = _client()
    first = client.get("/health").json()
    second = client.get("/health").json()
    assert first["status"] == second["status"] == "ok"