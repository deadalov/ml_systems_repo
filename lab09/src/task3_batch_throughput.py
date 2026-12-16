"""Task 3 [15]: throughput vs batch size [1..128] (same protocol: warm-up 10, reps 100).
throughput = batch_size / median latency. The whole sweep is repeated ROUNDS times
(interleaved) and the median over rounds is reported, because one sweep on a shared VM is noisy.
'Stops improving' = smallest batch that reaches >= 90% of the best throughput.
Output: results/task3_batch_throughput.csv + figure."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (RESULTS_DIR, FIG_DIR, DEFAULT_THREADS, get_model, load_fashion_mnist,
                    time_calls, percentiles, set_seed, save_json)

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
PLATEAU_FRACTION = 0.90
ROUNDS = 3


def main():
    set_seed()
    torch.set_num_threads(DEFAULT_THREADS)
    model = get_model()
    _, _, Xte, _ = load_fashion_mnist()
    raw = []
    for rnd in range(ROUNDS):
        for b in BATCHES:
            x = Xte[:b].contiguous()
            def call():
                with torch.inference_mode():
                    return model(x)
            _, meas = time_calls(call)
            p = percentiles(meas)
            raw.append({"round": rnd + 1, "batch": b, "p50_ms": p["p50"], "p95_ms": p["p95"],
                        "throughput_per_s": b / p["p50"] * 1000})
    raw = pd.DataFrame(raw)
    raw.round(4).to_csv(RESULTS_DIR / "task3_batch_throughput_rounds.csv", index=False)
    g = raw.groupby("batch")
    df = pd.DataFrame({
        "batch": BATCHES,
        "p50_ms": g.p50_ms.median().values,
        "p95_ms": g.p95_ms.median().values,
        "throughput_per_s": g.throughput_per_s.median().values,
        "throughput_min_round": g.throughput_per_s.min().values,
        "throughput_max_round": g.throughput_per_s.max().values,
    })
    df["latency_per_sample_ms"] = df.p50_ms / df.batch
    df["gain_vs_prev"] = df.throughput_per_s.pct_change()
    best_tp = df.throughput_per_s.max()
    plateau = int(df.batch[df.throughput_per_s >= PLATEAU_FRACTION * best_tp].iloc[0])
    df.round(4).to_csv(RESULTS_DIR / "task3_batch_throughput.csv", index=False)
    best = df.loc[df.throughput_per_s.idxmax()]
    save_json({"plateau_batch": plateau, "best_batch": int(best.batch),
               "best_throughput_per_s": float(best.throughput_per_s),
               "batch1_throughput_per_s": float(df.throughput_per_s[0])},
              "task3_summary.json")
    print(df.round(3).to_string(index=False))
    print("plateau at batch", plateau)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(df.batch, df.throughput_per_s, marker="o", color="#2a6fbb", label="throughput (median of rounds)")
    ax.fill_between(df.batch, df.throughput_min_round, df.throughput_max_round, color="#2a6fbb",
                    alpha=0.18, label=f"min-max over {ROUNDS} rounds")
    if plateau:
        ax.axvline(plateau, color="#c0392b", ls="--", lw=1.2,
                   label=f"reaches {int(PLATEAU_FRACTION*100)}% of best ~ batch {plateau}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
    ax.set_xlabel("batch size")
    ax.set_ylabel("images / second")
    ax.set_title(f"Task 3 - Throughput vs batch size (FashionCNN, {DEFAULT_THREADS} threads)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task3_throughput_vs_batch.png", dpi=150)


if __name__ == "__main__":
    main()
