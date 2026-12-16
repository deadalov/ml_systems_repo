"""Task 6 (optional stretch): simulate bit flips in int8-quantized weights
of the baseline CNN and measure which bit positions hurt accuracy most.
Quantization: symmetric per-tensor int8, w_q = round(w / scale), scale = max|w| / 127.
For each bit b in 0..7 we flip bit b in a random 0.5%, 2% and 5% of all weights (3 trials).
Output: results/task6_bitflips.csv + figure."""
import copy

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import RESULTS_DIR, FIG_DIR, load_mnist, accuracy, set_seed
from task1_corruptions import get_baseline

FLIP_FRACTIONS = [0.005, 0.02, 0.05]
TRIALS = 3


def quantize(model):
    q = {}
    for name, p in model.named_parameters():
        if p.dim() > 1:                                  # weights only, not biases
            scale = p.detach().abs().max() / 127.0
            q[name] = (torch.round(p.detach() / scale).clamp(-127, 127).to(torch.int8), scale)
    return q


def load_quantized(model, q):
    m = copy.deepcopy(model)
    sd = dict(m.named_parameters())
    with torch.no_grad():
        for name, (wq, scale) in q.items():
            sd[name].copy_(wq.float() * scale)
    return m


def flip_bits(q, bit, frac, rng):
    out = {}
    for name, (wq, scale) in q.items():
        flat = wq.view(torch.uint8).clone().flatten()   # reinterpret as raw bytes
        k = max(1, int(frac * flat.numel()))
        idx = torch.from_numpy(rng.choice(flat.numel(), k, replace=False))
        flat[idx] ^= (1 << bit)
        out[name] = (flat.view(torch.int8).view(wq.shape), scale)
    return out


def main():
    set_seed(42)
    _, _, Xte, yte = load_mnist()
    base = get_baseline()
    q = quantize(base)
    acc_fp32 = accuracy(base, Xte, yte)
    acc_int8 = accuracy(load_quantized(base, q), Xte, yte)
    print(f"fp32 acc={acc_fp32:.4f}  int8 acc={acc_int8:.4f}")

    rows = []
    for frac in FLIP_FRACTIONS:
        for bit in range(8):
            accs = []
            for t in range(TRIALS):
                rng = np.random.RandomState(1000 * bit + 10 * t + int(frac * 1000))
                accs.append(accuracy(load_quantized(base, flip_bits(q, bit, frac, rng)), Xte, yte))
            rows.append({"flip_fraction": frac, "bit": bit, "mean_acc": np.mean(accs),
                         "min_acc": np.min(accs), "max_acc": np.max(accs),
                         "drop_pp": (acc_int8 - np.mean(accs)) * 100})
    df = pd.DataFrame(rows)
    df.insert(0, "int8_clean_acc", acc_int8)
    df.round(4).to_csv(RESULTS_DIR / "task6_bitflips.csv", index=False)
    print(df.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for frac, color in zip(FLIP_FRACTIONS, ["#85c1e9", "#2a6fbb", "#c0392b"]):
        d = df[df.flip_fraction == frac]
        ax.plot(d.bit, d.mean_acc * 100, marker="o", color=color,
                label=f"{frac*100:g}% of weights flipped")
    ax.axhline(acc_int8 * 100, ls="--", color="gray", lw=1)
    ax.set_xticks(range(8), [f"bit {b}" + ("\n(sign)" if b == 7 else "") for b in range(8)], fontsize=8)
    ax.set_ylabel("test accuracy, %")
    ax.set_ylim(0, 105)
    ax.set_title("Task 6 - Which int8 weight bits hurt accuracy most")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task6_bitflips.png", dpi=150)


if __name__ == "__main__":
    main()
