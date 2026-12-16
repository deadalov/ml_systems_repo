"""Task 1: train and freeze the final model artifact.
- FashionCNN (lab03/lab09 architecture), full 60,000 Fashion-MNIST training images, 5 epochs
- saves model/fashion_cnn.pt, model/metadata.json (schema, accuracy, threshold, sha256)
- saves the fixed 1,000-image regression set  -> tests/fixtures/test_1000.npz
- saves the training reference for drift checks -> model/reference_stats.npz
Run from the repository root: python lab10/scripts/train_and_export.py"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.model import (LAB_DIR, MODEL_DIR, WEIGHTS_PATH, METADATA_PATH, CLASS_NAMES, MEAN, STD,
                       FashionCNN, preprocess_batch)

SEED = 42
EPOCHS = 5
DATA_DIR = LAB_DIR / "data"
FIXTURE = LAB_DIR / "tests" / "fixtures" / "test_1000.npz"


def main():
    from torchvision import datasets
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)
    Xtr_u8, ytr = tr.data.numpy(), tr.targets
    Xte_u8, yte = te.data.numpy(), te.targets.numpy()

    # fixed regression set: first 1,000 test images (seed-independent, never used in training)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIXTURE, images=Xte_u8[:1000], labels=yte[:1000])

    # training
    Xtr = preprocess_batch(Xtr_u8)
    model = FashionCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            b = perm[i:i + 64]
            loss = loss_fn(model(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {ep + 1}/{EPOCHS} loss={loss.item():.4f}")
    model.eval()

    with torch.inference_mode():
        acc_full = (model(preprocess_batch(Xte_u8)).argmax(1).numpy() == yte).mean()
        acc_1000 = (model(preprocess_batch(Xte_u8[:1000])).argmax(1).numpy() == yte[:1000]).mean()

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    sha = hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest()

    # drift reference: per-image mean intensity of every training image (in [0, 1])
    train_means = (Xtr_u8.reshape(len(Xtr_u8), -1).mean(1) / 255.0).astype(np.float32)
    np.savez_compressed(MODEL_DIR / "reference_stats.npz", image_mean=train_means)

    meta = {
        "model_name": "fashion-cnn",
        "model_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "architecture": "FashionCNN (lab03): conv16-conv32-fc128-fc10",
        "framework": f"torch {torch.__version__}",
        "weights_file": WEIGHTS_PATH.name, "weights_sha256": sha,
        "training": {"dataset": "Fashion-MNIST train (60,000)", "epochs": EPOCHS,
                     "optimizer": "Adam lr=1e-3 batch=64", "seed": SEED},
        "input_schema": {"field": "pixels", "shape": [28, 28], "dtype": "float32",
                         "range": [0.0, 1.0], "meaning": "grayscale pixel / 255",
                         "standardisation_inside_service": {"mean": MEAN, "std": STD}},
        "output_schema": {"probabilities": "10 floats, softmax, sum to 1",
                          "class_names": CLASS_NAMES},
        "accuracy_full_test_10000": float(acc_full),
        "accuracy_fixed_1000": float(acc_1000),
        "regression_threshold": round(float(acc_1000) - 0.02, 4),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
