"""Task 4: batch-size study [32, 64, 128, 256, 512], 5 epochs each, Adam lr=1e-3, no scheduler
(same learning rate for every batch size, so larger batches also mean fewer updates).
Records training throughput (samples/s, mean of epochs 2-5), peak memory, final accuracy.
Each run is a fresh process and its own MLflow run.
Output: results/task4_batch_size.csv + figure."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LAB_DIR
from common_study import run_train

BATCHES = [32, 64, 128, 256, 512]
RES = LAB_DIR / "results"


def main():
    rows = []
    for b in BATCHES:
        r = run_train([f"data.batch_size={b}", "train.epochs=5", "scheduler.name=none",
                       f"run_name=batch_{b}", "checkpoint.save_every_epoch=false"])
        h = r["history"]
        rows.append({"batch_size": b, "updates_per_epoch": int(np.ceil(55000 / b)),
                     "throughput_samples_s": float(np.mean([e["throughput_samples_s"] for e in h[1:]])),
                     "epoch_time_s": float(np.mean([e["epoch_time_s"] for e in h[1:]])),
                     "peak_rss_mb": r["peak_rss_mb"],
                     "train_mem_delta_mb": max(e["train_mem_delta_mb"] for e in h),
                     "final_train_loss": h[-1]["train_loss"], "final_val_acc": h[-1]["val_acc"],
                     "test_acc": r["test_acc"], "mlflow_run_id": r.get("mlflow_run_id")})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RES / "task4_batch_size.csv", index=False)
    print(df.drop(columns=["mlflow_run_id"]).round(4).to_string(index=False))
    # clean training-only memory numbers (see task4_memory_probe.py)
    import task4_memory_probe
    task4_memory_probe.main()
    df = pd.read_csv(RES / "task4_batch_size.csv")

    plot(df)


def plot(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    x = range(len(BATCHES))
    axes[0].plot(x, df.throughput_samples_s, marker="o", color="#2a6fbb")
    axes[0].set_ylabel("samples / s")
    axes[0].set_title("Training throughput")
    mem_col = "train_only_peak_delta_mb" if "train_only_peak_delta_mb" in df else "train_mem_delta_mb"
    axes[1].bar(x, df[mem_col], color="#7d3c98", label="measured (peak RSS growth, training steps)")
    if "activations_analytic_mb" in df:
        axes[1].plot(list(x), df.activations_analytic_mb, color="black", marker="_", ms=20, ls="none",
                     label="forward activations (analytic)")
        axes[1].legend(fontsize=7)
    axes[1].set_ylabel("MB above pre-training RSS")
    axes[1].set_title("Peak extra memory of training")
    axes[2].plot(x, df.test_acc * 100, marker="o", color="#1e8449", label="test")
    axes[2].plot(x, df.final_val_acc * 100, marker="s", color="#d68910", label="val")
    axes[2].set_ylabel("accuracy after 5 epochs, %")
    axes[2].set_title("Final accuracy (Adam, lr 1e-3)")
    axes[2].legend()
    for ax in axes:
        ax.set_xticks(list(x), [str(b) for b in BATCHES])
        ax.set_xlabel("batch size")
        ax.grid(alpha=0.3)
    fig.suptitle("Task 4 - Batch-size study (5 epochs each)")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "task4_batch_size.png", dpi=150)


if __name__ == "__main__":
    main()
