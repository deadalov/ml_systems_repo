"""Task 3: vary DataLoader num_workers in [0, 1, 2, 4, 8] and find the bottleneck.
For each value:
  (a) loader-only: iterate one full epoch of the training DataLoader without a model
      -> how fast the input pipeline alone can deliver batches;
  (b) full training: one epoch of training via the YAML pipeline (own process, MLflow run).
Machine: 2 vCPUs, so > 2 workers oversubscribes the CPU.
Output: results/task3_num_workers.csv + figure."""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LAB_DIR, build_data, load_config
from common_study import run_train

WORKERS = [0, 1, 2, 4, 8]
RES = LAB_DIR / "results"


def loader_only(nw):
    cfg = load_config(LAB_DIR / "configs" / "base.yaml", [f"data.num_workers={nw}"])
    loader, _, _ = build_data(cfg, torch.Generator().manual_seed(42))
    t0 = time.perf_counter()
    n = 0
    for x, _ in loader:
        n += len(x)
    return n / (time.perf_counter() - t0)


def main():
    rows = []
    for nw in WORKERS:
        lo = loader_only(nw)
        r = run_train([f"data.num_workers={nw}", "train.epochs=1", "scheduler.name=none",
                       f"run_name=workers_{nw}", "checkpoint.save_every_epoch=false"])
        h = r["history"][0]
        rows.append({"num_workers": nw, "loader_only_samples_s": lo,
                     "train_samples_s": h["throughput_samples_s"], "epoch_time_s": h["epoch_time_s"],
                     "peak_rss_mb": h["peak_rss_mb"]})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["train_speedup_vs_0"] = df.train_samples_s / df.train_samples_s[0]
    df.round(2).to_csv(RES / "task3_num_workers.csv", index=False)
    print(df.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(WORKERS))
    ax.plot(x, df.loader_only_samples_s, marker="s", color="#c0392b",
            label="data loader alone (no model)")
    ax.plot(x, df.train_samples_s, marker="o", color="#2a6fbb", label="full training step")
    ax.axvline(WORKERS.index(2), color="gray", ls=":", lw=1)
    ax.text(WORKERS.index(2) + 0.05, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] else 0,
            f"= {os.cpu_count()} vCPUs", color="gray", fontsize=8)
    ax.set_xticks(list(x), [str(w) for w in WORKERS])
    ax.set_xlabel("DataLoader num_workers")
    ax.set_ylabel("samples / second")
    ax.set_ylim(0, None)
    ax.set_title("Task 3 - Throughput vs num_workers (batch 64, 2 vCPU)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "figures" / "task3_num_workers.png", dpi=150)


if __name__ == "__main__":
    main()
