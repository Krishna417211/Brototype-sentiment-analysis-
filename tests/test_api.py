"""End-to-end smoke tests for the sentiment API."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "vader-sentiment"
    assert body["training_required"] is False


def test_predict_positive():
    r = client.post("/predict", json={"text": "@brototype this is amazing, loved it! 🔥"})
    assert r.status_code == 200
    assert r.json()["label"] == "positive"


def test_predict_negative():
    r = client.post("/predict", json={"text": "worst experience ever, total waste of money"})
    assert r.status_code == 200
    assert r.json()["label"] == "negative"


def test_predict_validation():
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 422


def test_batch():
    r = client.post("/predict/batch", json={"texts": ["Amazing mentors!", "Terrible support."]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 2
    assert body["summary"]["positive"] + body["summary"]["negative"] + body["summary"]["neutral"] == 2
