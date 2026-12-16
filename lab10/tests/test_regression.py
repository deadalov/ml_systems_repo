"""Regression test: accuracy on the fixed 1,000 test images must stay >= threshold
(threshold = accuracy of the released model on these images - 0.02, see model/metadata.json)."""
import json

import numpy as np
import torch

from app.model import METADATA_PATH, load_model, preprocess_batch


def test_accuracy_on_fixed_1000_above_threshold(fixed_set):
    imgs, labels = fixed_set
    assert len(imgs) == 1000
    model, meta = load_model()
    with torch.inference_mode():
        pred = model(preprocess_batch(imgs)).argmax(1).numpy()
    acc = float((pred == labels).mean())
    threshold = json.loads(METADATA_PATH.read_text())["regression_threshold"]
    print(f"accuracy on fixed 1000 = {acc:.4f}, threshold = {threshold:.4f}")
    assert acc >= threshold, f"accuracy {acc:.4f} fell below threshold {threshold:.4f}"


def test_service_path_matches_offline(client, fixed_set):
    """Predictions through the HTTP API must equal offline predictions (first 50 images)."""
    imgs, _ = fixed_set
    model, _ = load_model()
    with torch.inference_mode():
        offline = model(preprocess_batch(imgs[:50])).argmax(1).numpy()
    online = [client.post("/predict", json={"pixels": (im / 255.0).tolist()}).json()["predicted_class"]
              for im in imgs[:50]]
    assert np.array_equal(offline, np.array(online))
