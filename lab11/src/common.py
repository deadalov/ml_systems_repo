"""Shared helpers for Lab 11: data loading, models, training, evaluation."""
import os
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LAB_DIR / "data"
RESULTS_DIR = LAB_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, os.cpu_count() or 1))


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, name):
    with open(RESULTS_DIR / name, "w") as f:
        json.dump(obj, f, indent=2)


# --------------------------------------------------------------------------
# MNIST (5,000-image subset shipped inside the `mlxtend` package, so no
# download is needed). 500 images per class -> 4,000 train / 1,000 test.
# --------------------------------------------------------------------------
def load_mnist(seed: int = 42):
    from mlxtend.data import mnist_data

    X, y = mnist_data()
    X = (X / 255.0).astype(np.float32).reshape(-1, 1, 28, 28)
    y = y.astype(np.int64)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n_train = 4000
    return (torch.tensor(X[:n_train]), torch.tensor(y[:n_train]),
            torch.tensor(X[n_train:]), torch.tensor(y[n_train:]))


# --------------------------------------------------------------------------
# FashionMNIST - same dataset and 12,000-image training subset as lab03.
# torchvision downloads it into lab11/data on first run.
# --------------------------------------------------------------------------
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_fashion_mnist(n_train=12000):
    from torchvision import datasets
    tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)
    Xtr = (tr.data[:n_train].float() / 255.0).unsqueeze(1)
    Xte = (te.data.float() / 255.0).unsqueeze(1)
    return Xtr, tr.targets[:n_train].long(), Xte, te.targets.long()


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """MNIST CNN used for tasks 1, 2 and 6."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.25)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = self.drop(torch.flatten(x, 1))
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


class FashionMLP(nn.Module):
    """'Project model' for task 5 - the same MLP as lab03 (lab03_architectures.py).
    Input normalisation (0.2860, 0.3530) from lab03 is done inside forward(),
    so corruptions are applied to raw [0, 1] pixels."""

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = (x - 0.2860) / 0.3530
        x = self.flatten(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------
def fgsm(model, x, y, eps):
    """x_adv = clip(x + eps * sign(grad_x loss), 0, 1)."""
    if eps == 0:
        return x.detach()
    was_training = model.training
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad = torch.autograd.grad(loss, x)[0]
    x_adv = (x + eps * grad.sign()).clamp(0.0, 1.0).detach()
    model.train(was_training)
    return x_adv


def train(model, X, y, epochs=8, batch_size=64, lr=1e-3, seed=42,
          adv_eps=None, augment_fn=None):
    """Standard training.
    adv_eps   -> FGSM adversarial training (each batch: 50% clean + 50% FGSM).
    augment_fn-> function(batch) -> corrupted batch (used in task 5 fix)."""
    set_seed(seed)
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            xb, yb = X[b].to(DEVICE), y[b].to(DEVICE)
            if adv_eps is not None:
                half = len(xb) // 2
                x_adv = fgsm(model, xb[half:], yb[half:], adv_eps)
                xb = torch.cat([xb[:half], x_adv])
            if augment_fn is not None:
                xb = augment_fn(xb)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, batch_size=500):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(X[i:i + batch_size].to(DEVICE)).argmax(1).cpu())
    return torch.cat(out)


def accuracy(model, X, y):
    return (predict(model, X) == y).float().mean().item()


def adv_accuracy(model, X, y, eps, batch_size=500):
    correct = 0
    for i in range(0, len(X), batch_size):
        xb, yb = X[i:i + batch_size].to(DEVICE), y[i:i + batch_size].to(DEVICE)
        xa = fgsm(model, xb, yb, eps)
        with torch.no_grad():
            correct += (model(xa).argmax(1) == yb).sum().item()
    return correct / len(X)


# --------------------------------------------------------------------------
# Corruptions (images are in [0, 1])
# --------------------------------------------------------------------------
def gaussian_noise(X, sigma, seed=0):
    if sigma == 0:
        return X.clone()
    g = torch.Generator().manual_seed(seed)
    return (X + sigma * torch.randn(X.shape, generator=g)).clamp(0, 1)


def gaussian_blur(X, radius):
    if radius == 0:
        return X.clone()
    from torchvision.transforms.functional import gaussian_blur as tv_blur
    k = int(2 * round(3 * radius) + 1)          # kernel covers +-3 sigma
    return tv_blur(X, kernel_size=[k, k], sigma=[float(radius), float(radius)])


def brightness(X, factor):
    return (X * factor).clamp(0, 1)


def shift(X, dx, dy):
    """Translate images by (dx, dy) pixels, filling the gap with black (0)."""
    if dx == 0 and dy == 0:
        return X.clone()
    pad = max(abs(dx), abs(dy))
    P = F.pad(X, (pad, pad, pad, pad))
    h, w = X.shape[-2:]
    return P[..., pad - dy: pad - dy + h, pad - dx: pad - dx + w].clone()
