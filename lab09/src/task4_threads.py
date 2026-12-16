"""Task 4 [15]: vary CPU thread count [1, 2, 4, 8, max] and plot speedup vs ideal linear.
Workload: batch of 64 images (single-sample inference is too small to split across threads).
The sweep is repeated ROUNDS times (interleaved order); median p50 over rounds is reported.
Output: results/task4_threads.csv + figure."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (RESULTS_DIR, FIG_DIR, MAX_THREADS, get_model, load_fashion_mnist,
                    time_calls, percentiles, set_seed)

BATCH = 64
THREADS = sorted(set([1, 2, 4, 8, MAX_THREADS]))
ROUNDS = 3


def main():
    set_seed()
    model = get_model()
    _, _, Xte, _ = load_fashion_mnist()
    x = Xte[:BATCH].contiguous()
    raw = []
    for rnd in range(ROUNDS):
        for t in THREADS:
            torch.set_num_threads(t)
            def call():
                with torch.inference_mode():
                    return model(x)
            _, meas = time_calls(call)
            p = percentiles(meas)
            raw.append({"round": rnd + 1, "threads": t, "p50_ms": p["p50"], "p95_ms": p["p95"]})
    torch.set_num_threads(MAX_THREADS)
    raw = pd.DataFrame(raw)
    raw.round(4).to_csv(RESULTS_DIR / "task4_threads_rounds.csv", index=False)
    g = raw.groupby("threads")
    df = pd.DataFrame({"threads": THREADS,
                       "p50_ms": g.p50_ms.median().values,
                       "p50_min_round": g.p50_ms.min().values,
                       "p50_max_round": g.p50_ms.max().values,
                       "p95_ms": g.p95_ms.median().values})
    df["oversubscribed"] = df.threads > MAX_THREADS
    df["throughput_per_s"] = BATCH / df.p50_ms * 1000
    base = df.loc[df.threads == 1, "p50_ms"].item()
    df["speedup"] = base / df.p50_ms
    df["ideal_speedup"] = df.threads.astype(float)
    df["efficiency"] = df.speedup / df.threads.clip(upper=MAX_THREADS)
    df.round(4).to_csv(RESULTS_DIR / "task4_threads.csv", index=False)
    print(f"logical CPUs (max) = {MAX_THREADS}")
    print(df.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(df.threads, df.ideal_speedup, ls="--", color="gray", label="ideal linear speedup")
    ax.plot(df.threads, df.speedup, marker="o", color="#2a6fbb", label="measured speedup (median p50)")
    ax.fill_between(df.threads, base / df.p50_max_round, base / df.p50_min_round, color="#2a6fbb",
                    alpha=0.18, label=f"range over {ROUNDS} rounds")
    ax.axvline(MAX_THREADS, color="#c0392b", ls=":", lw=1.2,
               label=f"max = {MAX_THREADS} logical CPUs")
    for t, s in zip(df.threads, df.speedup):
        ax.annotate(f"{s:.2f}x", (t, s), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(THREADS, [str(t) for t in THREADS])
    ax.set_xlabel("torch.set_num_threads")
    ax.set_ylabel("speedup vs 1 thread")
    ax.set_title(f"Task 4 - Thread scaling (FashionCNN, batch {BATCH})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task4_thread_speedup.png", dpi=150)


if __name__ == "__main__":
    main()
