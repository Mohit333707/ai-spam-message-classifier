"""Tests for the FastAPI endpoints."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_stats():
    res = client.get("/api/stats")
    assert res.status_code == 200
    body = res.json()
    assert body["training_messages"] == 120
    assert body["holdout_accuracy"] >= 0.8


def test_classify_spam():
    res = client.post(
        "/api/classify",
        json={"text": "URGENT: Your bank account has been suspended. Verify your details immediately."},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["label"] == "spam"
    assert 0.0 <= body["spam_probability"] <= 1.0


def test_classify_ham():
    res = client.post(
        "/api/classify",
        json={"text": "Can you pick up some milk and bread on your way home?"},
    )
    assert res.status_code == 200
    assert res.json()["label"] == "ham"


def test_classify_too_short_rejected():
    res = client.post("/api/classify", json={"text": "hi"})
    assert res.status_code == 422


def test_batch():
    res = client.post(
        "/api/classify-batch",
        json={"texts": [
            "You have won $1000 cash prize! Reply WIN to claim now.",
            "Can we reschedule our call to Thursday?",
        ]},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 2
    assert body["spam_count"] == 1
    assert body["results"][0]["label"] == "spam"
    assert body["results"][1]["label"] == "ham"


def test_homepage_serves_frontend():
    res = client.get("/")
    assert res.status_code == 200
    assert "Spam Message Classifier" in res.text
