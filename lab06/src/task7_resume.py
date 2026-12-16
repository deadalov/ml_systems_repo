"""Task 7: interrupt training after epoch 3 and resume from the checkpoint.
  reference : 6 epochs without interruption
  run A     : same config, simulated crash after epoch 3 (checkpoint saved each epoch)
  run B     : resume from A's epoch-3 checkpoint (model, optimizer, scheduler, RNG and
              DataLoader-generator state) and continue to epoch 6
Adam + CosineAnnealingLR (so the scheduler state matters), seed 42.
Output: results/task7_resume.csv + figure."""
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
COMMON = ["train.epochs=6", "scheduler.name=cosine"]


def main():
    ref = run_train([*COMMON, "run_name=resume_reference"])
    a = run_train([*COMMON, "run_name=resume_interrupted", "train.stop_after_epoch=3"])
    assert a["interrupted"]
    b = run_train([*COMMON, "run_name=resume_resumed",
                   "train.resume_from=lab06/checkpoints/resume_interrupted/epoch_3.pt"])
    rows = []
    for e_ref, e_new in zip(ref["history"], b["history"]):
        rows.append({"epoch": e_ref["epoch"], "segment": "before crash" if e_new["epoch"] <= 3 else "after resume",
                     "ref_train_loss": e_ref["train_loss"], "resumed_train_loss": e_new["train_loss"],
                     "ref_val_acc": e_ref["val_acc"], "resumed_val_acc": e_new["val_acc"],
                     "ref_lr": e_ref["lr"], "resumed_lr": e_new["lr"]})
    df = pd.DataFrame(rows)
    df["abs_loss_diff"] = (df.ref_train_loss - df.resumed_train_loss).abs()
    df["abs_val_acc_diff"] = (df.ref_val_acc - df.resumed_val_acc).abs()
    df.to_csv(RES / "task7_resume.csv", index=False)
    pd.DataFrame([{"reference_test_acc": ref["test_acc"], "resumed_test_acc": b["test_acc"]}]).to_csv(
        RES / "task7_resume_test.csv", index=False)
    print(df.to_string(index=False))
    print("test acc reference", ref["test_acc"], "resumed", b["test_acc"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ep = df.epoch
    for ax, ref_col, new_col, ylabel in [(axes[0], "ref_train_loss", "resumed_train_loss", "training loss"),
                                         (axes[1], "ref_val_acc", "resumed_val_acc", "validation accuracy")]:
        ax.plot(ep, df[ref_col], color="gray", lw=6, alpha=0.35, label="reference (no interruption)")
        ax.plot(ep[ep <= 3], df[new_col][ep <= 3], color="#c0392b", marker="o", label="run A (epochs 1-3)")
        ax.plot(ep[ep >= 4], df[new_col][ep >= 4], color="#2a6fbb", marker="o", label="run B, resumed (4-6)")
        ax.axvline(3.5, color="black", ls=":", lw=1)
        ax.text(3.55, ax.get_ylim()[0] + 0.05 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "crash + resume",
                fontsize=8)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Task 7 - Resume from the epoch-3 checkpoint continues the curve exactly")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "task7_resume.png", dpi=150)


if __name__ == "__main__":
    main()
