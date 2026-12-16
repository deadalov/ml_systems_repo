"""Task 2 [30]: FGSM attack on the baseline CNN and adversarial training
defence (each batch = 50% clean + 50% FGSM with eps=0.03).
Output: results/task2_fgsm.csv, results/task2_tradeoff.csv + figures."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (RESULTS_DIR, FIG_DIR, SmallCNN, load_mnist, train, accuracy,
                    adv_accuracy, fgsm, set_seed)
from task1_corruptions import get_baseline, MODEL_DIR

EPSILONS = [0, 0.01, 0.02, 0.05, 0.1]
TRAIN_EPS = 0.03
EXTRA_EPS = 0.1             # extra (not required): stronger adversarial training
SEEDS = [42, 1, 2]          # trade-off is averaged over 3 training seeds


def get_adv_model(Xtr, ytr):
    path = MODEL_DIR / "cnn_adv_eps003.pt"
    set_seed(42)
    model = SmallCNN()
    if path.exists():
        model.load_state_dict(torch.load(path))
        model.eval()
    else:
        train(model, Xtr, ytr, epochs=8, adv_eps=TRAIN_EPS)
        torch.save(model.state_dict(), path)
    return model


def main():
    set_seed(42)
    Xtr, ytr, Xte, yte = load_mnist()
    base = get_baseline()
    adv = get_adv_model(Xtr, ytr)

    rows = []
    for seed in SEEDS:
        if seed == 42:
            models = [("baseline", base), ("adv_trained_eps0.03", adv)]
        else:
            set_seed(seed)
            b = train(SmallCNN(), Xtr, ytr, epochs=8, seed=seed)
            set_seed(seed)
            a = train(SmallCNN(), Xtr, ytr, epochs=8, seed=seed, adv_eps=TRAIN_EPS)
            models = [("baseline", b), ("adv_trained_eps0.03", a)]
        # extra experiment: stronger adversarial training makes the trade-off visible
        set_seed(seed)
        a2 = train(SmallCNN(), Xtr, ytr, epochs=8, seed=seed, adv_eps=EXTRA_EPS)
        models.append(("adv_trained_eps0.1", a2))
        for name, m in models:
            for e in EPSILONS:
                rows.append((seed, name, e, adv_accuracy(m, Xte, yte, e)))
    raw = pd.DataFrame(rows, columns=["seed", "model", "epsilon", "accuracy"])
    raw.to_csv(RESULTS_DIR / "task2_fgsm_all_seeds.csv", index=False)
    df = raw.groupby(["model", "epsilon"]).accuracy.agg(["mean", "std"]).reset_index()
    df = df.rename(columns={"mean": "accuracy", "std": "std"})
    df.round(4).to_csv(RESULTS_DIR / "task2_fgsm.csv", index=False)
    print(raw.pivot_table(index="epsilon", columns=["model", "seed"], values="accuracy").to_string())
    print(df.pivot(index="epsilon", columns="model", values="accuracy").round(4).to_string())

    # clean vs robust trade-off summary (mean over seeds)
    def acc_at(model_name, e):
        return df[(df.model == model_name) & (df.epsilon == e)].accuracy.item()

    trade = []
    for name in ["baseline", "adv_trained_eps0.03", "adv_trained_eps0.1"]:
        trade.append({"model": name, "clean_acc": acc_at(name, 0),
                      "robust_acc_eps0.02": acc_at(name, 0.02),
                      "robust_acc_eps0.05": acc_at(name, 0.05),
                      "robust_acc_eps0.1": acc_at(name, 0.1)})
    tdf = pd.DataFrame(trade)
    tdf.round(4).to_csv(RESULTS_DIR / "task2_tradeoff.csv", index=False)
    print(tdf.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, color, label in [("baseline", "#c0392b", "Baseline CNN"),
                               ("adv_trained_eps0.03", "#2a6fbb", "Adv. trained eps=0.03 (task)"),
                               ("adv_trained_eps0.1", "#7d3c98", "Adv. trained eps=0.1 (extra)")]:
        d = df[df.model == name]
        ax.errorbar(d.epsilon, d.accuracy * 100, yerr=d["std"] * 100, marker="o",
                    color=color, label=label, capsize=3)
    ax.axvline(TRAIN_EPS, ls="--", color="gray", lw=1)
    ax.text(TRAIN_EPS + 0.002, 72, "train eps", color="gray", fontsize=8)
    ax.set_xlabel("FGSM epsilon")
    ax.set_ylabel("test accuracy, %")
    ax.set_ylim(70, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    ax.set_title("Task 2 - FGSM: baseline vs adversarial training (mean of 3 seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task2_fgsm_curves.png", dpi=150)

    # adversarial examples
    x0, y0 = Xte[:1], yte[:1]
    fig, axes = plt.subplots(1, len(EPSILONS), figsize=(10, 2.3))
    for ax, e in zip(axes, EPSILONS):
        xa = fgsm(base, x0, y0, e)
        pred = base(xa).argmax(1).item()
        ax.imshow(xa[0, 0].detach(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"eps={e}\npred={pred} (true {y0.item()})", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task2_adversarial_examples.png", dpi=150)


if __name__ == "__main__":
    main()
