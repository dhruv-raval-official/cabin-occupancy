"""Tests for FastAPI endpoints and dashboard HTML rendering."""

from fastapi.testclient import TestClient

from app.api import create_app
from app.config import CabinConfig
from app.state import StateStore


def test_api_endpoints_and_dashboard() -> None:
    store = StateStore(
        cabins=[
            CabinConfig(id="alpha", name="Cabin Alpha", source=0),
            CabinConfig(id="beta", name="Cabin Beta", source="rtsp://localhost:8554/beta"),
        ],
        free_after_empty_checks=1,
    )
    store.record_detection("alpha", people_count=2)
    store.record_detection("beta", people_count=0)

    client = TestClient(create_app(store))

    resp = client.get("/api/cabins")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2
    assert data[0]["id"] == "alpha"
    assert data[0]["status"] == "occupied"
    assert data[0]["people_count"] == 2
    assert data[1]["id"] == "beta"
    assert data[1]["status"] == "free"
    assert data[1]["people_count"] == 0

    single = client.get("/api/cabins/alpha")
    assert single.status_code == 200
    assert single.json()["name"] == "Cabin Alpha"

    missing = client.get("/api/cabins/nope")
    assert missing.status_code == 404

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "cabins_total": 2,
        "cabins_occupied": 1,
        "cabins_free": 1,
        "cabins_unknown": 0,
    }

    html = client.get("/")
    assert html.status_code == 200
    assert "Cabin Occupancy" in html.text
    assert "/api/cabins" in html.text
