import os
import time
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from torchinfo import summary
from thop import profile
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("lab03/results", exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(Subset(train_dataset, range(12000)), batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

class FashionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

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

class FashionAttention(nn.Module):
    def __init__(self, patch_size=7, d_model=64, nhead=4):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 10)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        x = x.mean(dim=1)
        return self.classifier(x)

def hand_calculated_flops():
    mlp_flops = 2 * (784 * 256 + 256 * 128 + 128 * 10)
    cnn_flops = 2 * (28 * 28 * 1 * 16 * 9) + 2 * (14 * 14 * 16 * 32 * 9) + 2 * (1568 * 128) + 2 * (128 * 10)
    patch_flops = 2 * (16 * 1 * 64 * 49)
    attn_block = (4 * 2 * 16 * 64 * 64) + (4 * (16 ** 2) * 64)
    ffn_block = 2 * (16 * 64 * 128 + 16 * 128 * 64)
    cls_head = 2 * (64 * 10)
    attn_flops = patch_flops + attn_block + ffn_block + cls_head
    return {"MLP": mlp_flops, "CNN": cnn_flops, "Attention": attn_flops}

def train_and_evaluate(model, epochs=3):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            _, predicted = torch.max(model(images), 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

def measure_latency_ms(model, runs=200):
    model.eval()
    dummy_input = torch.randn(1, 1, 28, 28).to(device)
    with torch.no_grad():
        for _ in range(20):
            _ = model(dummy_input)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(dummy_input)
    end = time.perf_counter()
    return ((end - start) / runs) * 1000.0

if __name__ == "__main__":
    models = {"MLP": FashionMLP(), "CNN": FashionCNN(), "Attention": FashionAttention()}
    hand_flops = hand_calculated_flops()
    results = []
    dummy_input = torch.randn(1, 1, 28, 28).to(device)

    for name, model in models.items():
        summary(model, input_size=(1, 1, 28, 28), verbose=0)
        macs, params = profile(model.to(device), inputs=(dummy_input,), verbose=False)
        measured_flops = int(macs * 2)
        acc = train_and_evaluate(model, epochs=3)
        latency = measure_latency_ms(model)
        results.append({
            "Model": name,
            "Params": int(params),
            "Hand_FLOPs": hand_flops[name],
            "Measured_FLOPs": measured_flops,
            "Latency_ms": round(latency, 4),
            "Accuracy": round(acc, 2)
        })
        print(f"{name}: Acc={acc:.2f}%, Params={int(params)}, Hand_FLOPs={hand_flops[name]}, Measured_FLOPs={measured_flops}, Latency={latency:.3f}ms")

    with open("lab03/results/metrics_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    names = [r["Model"] for r in results]
    accs = [r["Accuracy"] for r in results]
    params_list = [r["Params"] / 1e3 for r in results]
    flops_list = [r["Measured_FLOPs"] / 1e6 for r in results]
    lat_list = [r["Latency_ms"] for r in results]

    for ax, x_vals, xlabel, title in zip(
        axes,
        [params_list, flops_list, lat_list],
        ["Parameters (Thousands)", "Measured FLOPs (Millions)", "Inference Latency (ms)"],
        ["Accuracy vs. Parameter Count", "Accuracy vs. FLOPs", "Accuracy vs. Latency"]
    ):
        ax.scatter(x_vals, accs, s=120, c=["#1f77b4", "#2ca02c", "#d62728"])
        for i, txt in enumerate(names):
            ax.annotate(txt, (x_vals[i], accs[i]), xytext=(6, 6), textcoords="offset points")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("lab03/results/tradeoff_plots.png", dpi=200)
