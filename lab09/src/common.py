"""Shared helpers for Lab 9: model (lab03 FashionCNN), data, timing, environment info."""
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LAB_DIR / "data"
MODEL_DIR = LAB_DIR / "models"
RESULTS_DIR = LAB_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
for d in (MODEL_DIR, RESULTS_DIR, FIG_DIR):
    d.mkdir(exist_ok=True, parents=True)

# ---- protocol constants (see report/protocol.md) ----------------------------
SEED = 42
WARMUP = 10
REPS = 100
MAX_THREADS = os.cpu_count() or 1
DEFAULT_THREADS = MAX_THREADS


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, name):
    with open(RESULTS_DIR / name, "w") as f:
        json.dump(obj, f, indent=2)


# ---- model: identical to FashionCNN in lab03/src/lab03_architectures.py -------
class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)


def load_fashion_mnist(n_train=12000):
    """Same data and normalisation as lab03 (12,000-image training subset)."""
    from torchvision import datasets
    tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)
    norm = lambda d: ((d.float() / 255.0 - 0.2860) / 0.3530).unsqueeze(1)
    return norm(tr.data[:n_train]), tr.targets[:n_train], norm(te.data), te.targets


def train_model(epochs=3, batch_size=64, lr=1e-3):
    set_seed()
    Xtr, ytr, _, _ = load_fashion_mnist()
    model = FashionCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch_size):
            b = perm[i:i + batch_size]
            loss = loss_fn(model(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def get_model():
    path = MODEL_DIR / "fashion_cnn.pt"
    model = FashionCNN()
    if path.exists():
        model.load_state_dict(torch.load(path))
    else:
        model = train_model()
        torch.save(model.state_dict(), path)
    model.eval()
    return model


def test_accuracy(model):
    _, _, Xte, yte = load_fashion_mnist()
    with torch.inference_mode():
        return (model(Xte).argmax(1) == yte).float().mean().item()


# ---- timing ------------------------------------------------------------------
def time_calls(fn, warmup=WARMUP, reps=REPS):
    """Return (warm-up latencies, measured latencies) in milliseconds.
    Every call is timed individually with perf_counter_ns."""
    warm, meas = [], []
    for i in range(warmup + reps):
        t0 = time.perf_counter_ns()
        fn()
        dt = (time.perf_counter_ns() - t0) / 1e6
        (warm if i < warmup else meas).append(dt)
    return np.array(warm), np.array(meas)


def percentiles(x):
    x = np.asarray(x)
    return {"p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "mean": float(x.mean()),
            "std": float(x.std()), "min": float(x.min()), "max": float(x.max())}


def environment():
    import onnxruntime
    info = {
        "cpu": "unknown", "logical_cpus": os.cpu_count(),
        "python": platform.python_version(), "torch": torch.__version__,
        "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
        "os": platform.platform(), "torch_default_threads": torch.get_num_threads(),
    }
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        info["cpu"] = platform.processor()
    return info
