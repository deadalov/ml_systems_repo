"""Task 5: learning-rate schedules x optimizers under an equal 10-epoch budget.
Optimizers: SGD + momentum 0.9 (lr 0.02) and Adam (lr 1e-3).
Schedules: StepLR (step 4, gamma 0.1), CosineAnnealingLR (T_max 10),
ReduceLROnPlateau (on val loss, factor 0.1, patience 1). Batch 64, seed 42.
Output: results/task5_optim_sched.csv, results/task5_histories.json + figure."""
import json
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
OPTIMS = {"sgd": ["optim.name=sgd", "optim.lr=0.02", "optim.momentum=0.9"],
          "adam": ["optim.name=adam", "optim.lr=0.001"]}
SCHEDS = ["step", "cosine", "plateau"]


def main():
    rows, hist = [], {}
    for o, o_over in OPTIMS.items():
        for s in SCHEDS:
            name = f"{o}_{s}"
            r = run_train([*o_over, f"scheduler.name={s}", "train.epochs=10", f"run_name={name}",
                           "checkpoint.save_every_epoch=false"])
            h = r["history"]
            hist[name] = h
            best = max(h, key=lambda e: e["val_acc"])
            rows.append({"optimizer": o, "scheduler": s, "final_val_acc": h[-1]["val_acc"],
                         "best_val_acc": best["val_acc"], "best_epoch": best["epoch"],
                         "test_acc": r["test_acc"], "final_train_loss": h[-1]["train_loss"],
                         "final_val_loss": h[-1]["val_loss"], "final_lr": h[-1]["lr"],
                         "total_time_s": r["total_time_s"], "mlflow_run_id": r.get("mlflow_run_id")})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RES / "task5_optim_sched.csv", index=False)
    (RES / "task5_histories.json").write_text(json.dumps(hist, indent=1))
    print(df.drop(columns=["mlflow_run_id"]).round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = {"step": "#c0392b", "cosine": "#2a6fbb", "plateau": "#1e8449"}
    for name, h in hist.items():
        o, s = name.split("_")
        ls = "-" if o == "adam" else "--"
        ep = [e["epoch"] for e in h]
        axes[0].plot(ep, [e["val_acc"] * 100 for e in h], ls=ls, color=colors[s], label=name)
        axes[1].plot(ep, [e["train_loss"] for e in h], ls=ls, color=colors[s], label=name)
        axes[2].plot(ep, [e["lr"] for e in h], ls=ls, color=colors[s], marker=".", label=name)
    axes[0].set_ylabel("validation accuracy, %")
    axes[1].set_ylabel("training loss")
    axes[2].set_ylabel("learning rate (log)")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Task 5 - Optimizer x LR schedule, 10 epochs each (solid = Adam, dashed = SGD+momentum)")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "task5_optim_sched.png", dpi=150)


if __name__ == "__main__":
    main()
