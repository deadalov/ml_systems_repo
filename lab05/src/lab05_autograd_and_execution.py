import os, math, time, json
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

np.random.seed(42)
torch.manual_seed(42)
os.makedirs("lab05/results", exist_ok=True)

# =========================================================
# 1. Скалярный движок автодифференцирования (Micro-Autograd)
# =========================================================
class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1.0 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

# =========================================================
# 2. Валидация против PyTorch autograd и численных градиентов
# =========================================================
def validate_autograd():
    x_val, w_val, b_val = 2.0, -3.0, 1.0

    # 2a. Наш скалярный движок
    x = Value(x_val)
    w = Value(w_val)
    b = Value(b_val)
    y = (x * w + b).tanh()
    L = (y - 0.5) * (y - 0.5)
    L.backward()
    custom_grads = {"dx": x.grad, "dw": w.grad, "db": b.grad}

    # 2b. PyTorch autograd
    xt = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_val, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    yt = torch.tanh(xt * wt + bt)
    Lt = (yt - 0.5) ** 2
    Lt.backward()
    torch_grads = {"dx": float(xt.grad), "dw": float(wt.grad), "db": float(bt.grad)}

    # 2c. Численные градиенты (Finite Differences)
    eps = 1e-6
    def f(xv, wv, bv):
        return (math.tanh(xv * wv + bv) - 0.5) ** 2
    num_grads = {
        "dx": (f(x_val + eps, w_val, b_val) - f(x_val - eps, w_val, b_val)) / (2 * eps),
        "dw": (f(x_val, w_val + eps, b_val) - f(x_val, w_val - eps, b_val)) / (2 * eps),
        "db": (f(x_val, w_val, b_val + eps) - f(x_val, w_val, b_val - eps)) / (2 * eps)
    }

    max_err_torch = max(abs(custom_grads[k] - torch_grads[k]) for k in custom_grads)
    max_err_num = max(abs(custom_grads[k] - num_grads[k]) for k in custom_grads)
    return {
        "custom_engine_grads": custom_grads,
        "pytorch_autograd_grads": torch_grads,
        "numerical_grads": num_grads,
        "max_abs_diff_vs_pytorch": max_err_torch,
        "max_abs_diff_vs_numerical": max_err_num
    }

# =========================================================
# 3. Обучение мини-модели на make_moons (на нашем движке)
# =========================================================
def train_tiny_moons():
    X, y = make_moons(n_samples=60, noise=0.1, random_state=42)
    y_scaled = y * 2 - 1  # метки в {-1, +1}

    # Маленький 2-слойный перцептрон: 2 -> 4 -> 1
    rng = np.random.default_rng(42)
    W1 = [[Value(rng.normal(0, 0.5)) for _ in range(2)] for _ in range(4)]
    b1 = [Value(0.0) for _ in range(4)]
    W2 = [Value(rng.normal(0, 0.5)) for _ in range(4)]
    b2 = Value(0.0)
    params = [p for row in W1 for p in row] + b1 + W2 + [b2]

    def forward_one(x_row):
        h = [(W1[i][0] * x_row[0] + W1[i][1] * x_row[1] + b1[i]).tanh() for i in range(4)]
        out = sum((W2[i] * h[i] for i in range(4)), b2).tanh()
        return out

    losses = []
    lr = 0.08
    for epoch in range(40):
        preds = [forward_one(x_row) for x_row in X]
        loss = sum(((yp - yt) * (yp - yt) for yp, yt in zip(preds, y_scaled)), Value(0.0)) * (1.0 / len(X))
        for p in params:
            p.grad = 0.0
        loss.backward()
        for p in params:
            p.data -= lr * p.grad
        losses.append(loss.data)

    correct = sum(1 for yp, yt in zip(preds, y_scaled) if (yp.data > 0) == (yt > 0))
    acc = 100.0 * correct / len(X)
    return losses, acc

# =========================================================
# 4. Eager vs. Traced / Compiled & Contiguous vs. Non-Contiguous
# =========================================================
class BenchmarkBlock(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x):
        # Несколько поэлементных операций, которые хорошо фьюзятся при трассировке/компиляции
        h = torch.sin(self.fc1(x))
        h = torch.relu(h) * 0.5 + torch.cos(h) * 0.5
        return torch.tanh(self.fc2(h) + x)

def benchmark_execution_modes():
    model = BenchmarkBlock(256).eval()
    x = torch.randn(512, 256)
    runs = 400

    # Eager
    with torch.no_grad():
        for _ in range(30):
            _ = model(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(x)
        eager_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    # JIT Trace
    traced_model = torch.jit.trace(model, x)
    traced_model = torch.jit.optimize_for_inference(traced_model)
    with torch.no_grad():
        for _ in range(30):
            _ = traced_model(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = traced_model(x)
        traced_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    return {"eager_ms": round(eager_ms, 4), "jit_traced_ms": round(traced_ms, 4)}

def benchmark_contiguity():
    base = torch.randn(1024, 1024)
    contig = base.clone().contiguous()
    non_contig = base.t()  # транспонированное представление без копирования (is_contiguous() == False)
    runs = 500

    for _ in range(30):
        _ = (contig * 2.0 + 1.0).sum()
        _ = (non_contig * 2.0 + 1.0).sum()

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = (contig * 2.0 + 1.0).sum()
    contig_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = (non_contig * 2.0 + 1.0).sum()
    non_contig_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    return {
        "contiguous_is_contiguous": bool(contig.is_contiguous()),
        "non_contiguous_is_contiguous": bool(non_contig.is_contiguous()),
        "contiguous_ms": round(contig_ms, 4),
        "non_contiguous_ms": round(non_contig_ms, 4)
    }

if __name__ == "__main__":
    print("1. Проверка скалярного Autograd против PyTorch и численных градиентов...")
    grad_check = validate_autograd()
    print("   Макс. ошибка vs PyTorch:", grad_check["max_abs_diff_vs_pytorch"])

    print("2. Обучение мини-модели на make_moons...")
    losses, moons_acc = train_tiny_moons()
    print(f"   Точность на make_moons: {moons_acc:.2f}% (Loss: {losses[0]:.3f} -> {losses[-1]:.3f})")

    print("3. Сравнение Eager vs JIT Traced...")
    exec_timings = benchmark_execution_modes()
    print("   Тайминги (мс):", exec_timings)

    print("4. Замер Contiguous vs Non-Contiguous тензоров...")
    contig_timings = benchmark_contiguity()
    print("   Тайминги памяти (мс):", contig_timings)

    summary_data = {
        "autograd_validation": grad_check,
        "make_moons_training": {
            "initial_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4),
            "accuracy_percent": round(moons_acc, 2)
        },
        "execution_modes_ms": exec_timings,
        "contiguity_benchmark_ms": contig_timings
    }

    with open("lab05/results/lab05_metrics.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(losses, color="#1f77b4", linewidth=2)
    axes[0].set_title(f"make_moons Loss (Acc: {moons_acc:.1f}%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].bar(["Eager", "JIT Traced"], [exec_timings["eager_ms"], exec_timings["jit_traced_ms"]], color=["#ff7f0e", "#2ca02c"])
    axes[1].set_title("Eager vs. Traced Execution (ms)")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    axes[2].bar(["Contiguous", "Non-Contiguous"], [contig_timings["contiguous_ms"], contig_timings["non_contiguous_ms"]], color=["#1f77b4", "#d62728"])
    axes[2].set_title("Contiguous vs. Non-Contiguous (ms)")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("lab05/results/lab05_benchmarks.png", dpi=200)
    print("5. Готово! Все результаты сохранены в lab05/results/")
