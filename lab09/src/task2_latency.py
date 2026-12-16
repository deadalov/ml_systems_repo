"""Task 2 [20]: single-sample latency (p50 / p95 / p99), histogram, cold start.
Runs RUNS independent processes (latency_worker.py) -> also gives run-to-run variation.
Output: results/task2_*.json/csv + figures."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR, FIG_DIR, get_model, test_accuracy, percentiles, save_json, environment

RUNS = 5
HERE = Path(__file__).resolve().parent


def run_workers(backend, runs=RUNS):
    out = []
    for _ in range(runs):
        r = subprocess.run([sys.executable, str(HERE / "latency_worker.py"), backend],
                           capture_output=True, text=True, check=True, cwd=HERE)
        out.append(json.loads(r.stdout.strip().splitlines()[-1]))
    return out


def main():
    model = get_model()                       # train once (not timed) if needed
    env = environment()
    env["fashion_cnn_test_accuracy"] = test_accuracy(model)
    save_json(env, "environment.json")
    print(env)

    runs = run_workers("torch")
    save_json(runs, "task2_raw_torch.json")

    rows = []
    for i, r in enumerate(runs):
        p = percentiles(r["measured_ms"])
        rows.append({"run": i + 1, "cold_first_call_ms": r["warmup_ms"][0],
                     "warm_call_2_ms": r["warmup_ms"][1],
                     "startup_ms": r["startup_ms"], **p})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS_DIR / "task2_latency_per_run.csv", index=False)

    pooled = np.concatenate([r["measured_ms"] for r in runs])
    summary = {
        "pooled_500": percentiles(pooled),
        "run_to_run_p50_min": float(df.p50.min()), "run_to_run_p50_max": float(df.p50.max()),
        "run_to_run_p50_cv_percent": float(df.p50.std(ddof=1) / df.p50.mean() * 100),
        "cold_first_call_ms_median": float(df.cold_first_call_ms.median()),
        "cold_vs_p50_ratio": float(df.cold_first_call_ms.median() / df.p50.median()),
        "throughput_single_sample_per_s": float(1000 / percentiles(pooled)["p50"]),
    }
    save_json(summary, "task2_latency_summary.json")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))

    # histogram of measured latencies
    p = summary["pooled_500"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(pooled, bins=60, color="#2a6fbb", alpha=0.85)
    for k, c in [("p50", "#1e8449"), ("p95", "#d68910"), ("p99", "#c0392b")]:
        ax.axvline(p[k], color=c, ls="--", lw=1.3, label=f"{k} = {p[k]:.3f} ms")
    ax.set_xlabel("latency per single-sample inference, ms")
    ax.set_ylabel("count")
    ax.set_title(f"Task 2 - FashionCNN single-sample latency ({RUNS} runs x 100 reps, PyTorch)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task2_latency_histogram.png", dpi=150)

    # cold start: call index vs latency (warm-up + first measured calls)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, r in enumerate(runs):
        seq = r["warmup_ms"] + r["measured_ms"][:20]
        ax.plot(range(1, len(seq) + 1), seq, marker=".", lw=1, label=f"run {i+1}")
    ax.axvspan(0.5, 10.5, color="gray", alpha=0.12, label="warm-up (discarded)")
    ax.set_yscale("log")
    ax.set_xlabel("call number in a fresh process")
    ax.set_ylabel("latency, ms (log scale)")
    ax.set_title("Task 2 - Cold start: first calls are much slower")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task2_cold_start.png", dpi=150)


if __name__ == "__main__":
    main()
