"""Tests for the FastAPI service using a fake generator (no model needed)."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from app.server import create_app


def fake_generate(prompt, seconds):
    frames = int(seconds * 20)
    return np.zeros((frames, 22, 3), dtype=np.float32)


@pytest.fixture()
def client():
    return TestClient(create_app(fake_generate, {"device": "test"}))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_generate_returns_joints(client):
    r = client.post("/generate", json={"prompt": "a person walks forward", "seconds": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["shape"] == [40, 22, 3]
    assert body["fps"] == 20
    assert len(body["joints"]) == 40


@pytest.mark.parametrize("payload", [
    {"prompt": "", "seconds": 4},
    {"prompt": "walk", "seconds": 0},
    {"prompt": "walk", "seconds": 99},
    {"seconds": 4},
])
def test_generate_rejects_bad_input(client, payload):
    assert client.post("/generate", json=payload).status_code == 422


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "FloodDiffusion" in r.text
