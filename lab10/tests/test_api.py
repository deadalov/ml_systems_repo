"""API tests with FastAPI TestClient."""
import json

import numpy as np
import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"


def test_predict_ok(client, valid_image):
    r = client.post("/predict", json={"pixels": valid_image})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
    assert 0 <= body["predicted_class"] <= 9
    assert body["confidence"] == pytest.approx(max(body["probabilities"]))


def test_predict_correct_on_known_image(client, fixed_set):
    imgs, labels = fixed_set
    r = client.post("/predict", json={"pixels": (imgs[0] / 255.0).tolist()})
    assert r.json()["predicted_class"] == int(labels[0])     # image 0 = Ankle boot


@pytest.mark.parametrize("payload", [
    {"pixels": np.zeros((10, 10)).tolist()},          # wrong shape
    {"pixels": np.full((28, 28), 2.0).tolist()},      # out of range
    {"pixels": (np.ones((28, 28)) * 255).tolist()},   # raw 0..255 instead of 0..1
    {"pixels": [["x"] * 28] * 28},                    # not numbers
    {"wrong_field": []},                              # missing field
])
def test_predict_bad_input_returns_400(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    body = r.json()
    assert "error" in body and body["details"]


def test_predict_invalid_json_returns_400(client):
    r = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_model_loaded_once(client, valid_image):
    from app.main import STATE
    for _ in range(5):
        client.post("/predict", json={"pixels": valid_image})
    assert STATE["load_count"] == 1


def test_request_is_logged(client, valid_image):
    from app.main import STATE
    path = STATE["logger"].path
    before = sum(1 for _ in open(path)) if path.exists() else 0
    client.post("/predict", json={"pixels": valid_image})
    lines = open(path).read().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    for key in ["time", "input_hash", "prediction", "confidence", "latency_ms"]:
        assert key in rec
