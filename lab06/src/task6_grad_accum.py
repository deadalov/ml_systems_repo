"""Task 6: gradient accumulation - emulate batch 256 with batch 64 x 4 accumulation steps.
Both runs: Adam lr 1e-3, no scheduler, 5 epochs, seed 42, same shuffling (the sampler draws the
same permutation, so 4 consecutive micro-batches of 64 = exactly one batch of 256).
Loss is divided by the number of accumulation steps before backward().
Output: results/task6_grad_accum.csv + figure."""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LAB_DIR
from common_study import run_train

RES = LAB_DIR / "results"
RUNS = {"batch256_accum1": ["data.batch_size=256", "optim.grad_accum_steps=1"],
        "batch64_accum4": ["data.batch_size=64", "optim.grad_accum_steps=4"]}


def main():
    hist, rows = {}, []
    for name, over in RUNS.items():
        r = run_train([*over, "train.epochs=5", "scheduler.name=none", f"run_name={name}",
                       "checkpoint.save_every_epoch=false"])
        hist[name] = r["history"]
        for e in r["history"]:
            rows.append({"run": name, **{k: e[k] for k in ["epoch", "train_loss", "train_acc",
                         "val_loss", "val_acc", "epoch_time_s", "train_mem_delta_mb"]}})
        rows.append({"run": name, "epoch": "test", "val_acc": r["test_acc"]})
    df = pd.DataFrame(rows)
    df.round(5).to_csv(RES / "task6_grad_accum.csv", index=False)
    print(df.round(5).to_string(index=False))

    a, b = hist["batch256_accum1"], hist["batch64_accum4"]
    diff = pd.DataFrame({"epoch": [e["epoch"] for e in a],
                         "train_loss_256": [e["train_loss"] for e in a],
                         "train_loss_64x4": [e["train_loss"] for e in b],
                         "val_acc_256": [e["val_acc"] for e in a],
                         "val_acc_64x4": [e["val_acc"] for e in b]})
    diff["abs_loss_diff"] = (diff.train_loss_256 - diff.train_loss_64x4).abs()
    diff["abs_val_acc_diff_pp"] = (diff.val_acc_256 - diff.val_acc_64x4).abs() * 100
    diff.round(6).to_csv(RES / "task6_grad_accum_comparison.csv", index=False)
    print(diff.round(6).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, h, c, ls in [("batch 256", a, "#c0392b", "-"), ("batch 64 x accum 4", b, "#2a6fbb", "--")]:
        ep = [e["epoch"] for e in h]
        axes[0].plot(ep, [e["train_loss"] for e in h], color=c, ls=ls, marker="o", label=name)
        axes[1].plot(ep, [e["val_acc"] * 100 for e in h], color=c, ls=ls, marker="o", label=name)
    axes[0].set_ylabel("training loss")
    axes[1].set_ylabel("validation accuracy, %")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Task 6 - Gradient accumulation reproduces batch-256 training")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "task6_grad_accum.png", dpi=150)


if __name__ == "__main__":
    main()
