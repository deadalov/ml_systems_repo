"""Model definition, input schema constants and preprocessing (shared by the service,
the tests and the training script)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LAB_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = LAB_DIR / "model"
WEIGHTS_PATH = MODEL_DIR / "fashion_cnn.pt"
METADATA_PATH = MODEL_DIR / "metadata.json"

# ---- schema -------------------------------------------------------------------
IMAGE_SHAPE = (28, 28)          # one grayscale image
PIXEL_MIN, PIXEL_MAX = 0.0, 1.0  # "normalized" = raw pixel / 255
NUM_CLASSES = 10
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
# standardisation done inside the service (same as lab03 / lab09)
MEAN, STD = 0.5, 0.5   # DELIBERATE BUG for the CI failing-run demo (correct: 0.2860, 0.3530)


class InputError(ValueError):
    """Raised for any invalid input; the API turns it into HTTP 400."""


class FashionCNN(nn.Module):
    """Same architecture as lab03 / lab09 FashionCNN."""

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


def validate_image(pixels) -> np.ndarray:
    """Check shape 28x28, numeric, finite, values in [0, 1]. Returns float32 array."""
    if not isinstance(pixels, (list, tuple, np.ndarray)) or len(pixels) != IMAGE_SHAPE[0]:
        n = len(pixels) if hasattr(pixels, "__len__") else "?"
        raise InputError(f"image must have {IMAGE_SHAPE[0]} rows, got {n}")
    for i, row in enumerate(pixels):
        if not hasattr(row, "__len__") or len(row) != IMAGE_SHAPE[1]:
            n = len(row) if hasattr(row, "__len__") else "?"
            raise InputError(f"row {i} must have {IMAGE_SHAPE[1]} values, got {n}")
    try:
        arr = np.asarray(pixels, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputError("all pixel values must be numbers")
    if arr.shape != IMAGE_SHAPE:
        raise InputError(f"image shape must be {IMAGE_SHAPE}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise InputError("pixel values must be finite (no NaN or Inf)")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < PIXEL_MIN or hi > PIXEL_MAX:
        raise InputError(f"pixel values must be in [{PIXEL_MIN}, {PIXEL_MAX}] "
                         f"(raw/255); got min={lo:.4g}, max={hi:.4g}")
    return arr


def preprocess(arr: np.ndarray) -> torch.Tensor:
    """[28, 28] in [0, 1] -> standardised tensor [1, 1, 28, 28]."""
    x = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    return ((x - MEAN) / STD).reshape(1, 1, *IMAGE_SHAPE)


def preprocess_batch(arr_uint8: np.ndarray) -> torch.Tensor:
    """[N, 28, 28] uint8 -> standardised tensor [N, 1, 28, 28] (offline evaluation)."""
    x = torch.from_numpy(arr_uint8.astype(np.float32) / 255.0)
    return ((x - MEAN) / STD).unsqueeze(1)


def input_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def load_model():
    torch.set_num_threads(1)   # one thread per request: avoids oversubscription (lab09 task 4)
    model = FashionCNN()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    meta = json.loads(METADATA_PATH.read_text())
    return model, meta


@torch.inference_mode()
def predict_proba(model, x: torch.Tensor) -> np.ndarray:
    return torch.softmax(model(x), dim=1).numpy()
