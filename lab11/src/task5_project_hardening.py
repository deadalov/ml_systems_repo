"""Task 5 [30]: individual project hardening.
Project model = FashionMLP from lab03 (FashionMNIST, 12,000 training images).
1) corruption test (noise, blur, brightness + small shifts)
2) error-slice analysis (per class, per corruption, per image intensity, top confusions)
3) fix the most serious weakness -> corruption/shift-augmented training
4) before/after comparison.
Output: results/task5_*.csv, results/task5_summary.json + figure."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (RESULTS_DIR, FIG_DIR, FASHION_CLASSES, FashionMLP, load_fashion_mnist,
                    train, predict, gaussian_noise, gaussian_blur, brightness, shift,
                    save_json, set_seed)

EPOCHS = 10

# Test suite: slice name -> function(X)
SUITE = {
    "clean": lambda X: X,
    "noise_0.1": lambda X: gaussian_noise(X, 0.1),
    "noise_0.2": lambda X: gaussian_noise(X, 0.2),
    "blur_1": lambda X: gaussian_blur(X, 1),
    "blur_2": lambda X: gaussian_blur(X, 2),
    "bright_0.5": lambda X: brightness(X, 0.5),
    "bright_1.5": lambda X: brightness(X, 1.5),
    "shift_2px_right": lambda X: shift(X, 2, 0),
    "shift_2px_down": lambda X: shift(X, 0, 2),
    "shift_3px_diag": lambda X: shift(X, 3, 3),
}


def augment(xb):
    """The fix: one random corruption for half of every training batch."""
    xb = xb.clone()
    n = len(xb)
    for i in torch.randperm(n)[: n // 2].tolist():
        x = xb[i:i + 1]
        op = np.random.randint(4)
        if op == 0:
            x = (x + np.random.uniform(0, 0.2) * torch.randn_like(x)).clamp(0, 1)
        elif op == 1:
            x = gaussian_blur(x, int(np.random.choice([1, 2])))
        elif op == 2:
            x = brightness(x, np.random.uniform(0.5, 1.5))
        else:
            x = shift(x, np.random.randint(-3, 4), np.random.randint(-3, 4))
        xb[i:i + 1] = x
    return xb


def evaluate_suite(model, Xte, yte):
    rows, preds = [], {}
    for name, fn in SUITE.items():
        p = predict(model, fn(Xte))
        preds[name] = p
        rows.append({"slice": name, "accuracy": (p == yte).float().mean().item()})
    return pd.DataFrame(rows), preds


def per_class(preds, yte):
    rows = []
    for c, cname in enumerate(FASHION_CLASSES):
        m = yte == c
        accs = {k: (p[m] == c).float().mean().item() for k, p in preds.items()}
        worst = min(accs, key=accs.get)
        rows.append({"class": cname, "n": int(m.sum()), "clean_acc": accs["clean"],
                     "worst_slice": worst, "worst_slice_acc": accs[worst]})
    return pd.DataFrame(rows)


def intensity_slices(Xte, yte, pred):
    """Slice by mean pixel intensity (dark/small items vs bright/large items)."""
    inten = Xte.mean(dim=(1, 2, 3)).numpy()
    q = np.quantile(inten, [0, 0.25, 0.5, 0.75, 1])
    rows = []
    for i, lab in enumerate(["Q1 darkest", "Q2", "Q3", "Q4 brightest"]):
        m = (inten >= q[i]) & (inten <= q[i + 1])
        rows.append({"intensity_quartile": lab, "n": int(m.sum()),
                     "accuracy": (pred.numpy()[m] == yte.numpy()[m]).mean()})
    return pd.DataFrame(rows)


def top_confusions(pred, yte, k=5):
    pairs = pd.Series([f"{FASHION_CLASSES[t]} -> {FASHION_CLASSES[p]}"
                       for t, p in zip(yte.tolist(), pred.tolist()) if t != p])
    return pairs.value_counts().head(k)


def main():
    Xtr, ytr, Xte, yte = load_fashion_mnist()

    # ---------------- before ----------------
    set_seed(42)
    before = train(FashionMLP(), Xtr, ytr, epochs=EPOCHS, seed=42)
    res_b, preds_b = evaluate_suite(before, Xte, yte)

    pc = per_class(preds_b, yte)
    inten = intensity_slices(Xte, yte, preds_b["clean"])
    conf = pd.concat({"clean": top_confusions(preds_b["clean"], yte),
                      "shift_3px_diag": top_confusions(preds_b["shift_3px_diag"], yte)})
    pc.round(4).to_csv(RESULTS_DIR / "task5_error_slices_per_class.csv", index=False)
    inten.round(4).to_csv(RESULTS_DIR / "task5_error_slices_intensity.csv", index=False)
    conf.rename("count").to_csv(RESULTS_DIR / "task5_top_confusions.csv")
    pd.set_option("display.width", 200)
    print(pc.round(3).to_string(index=False))
    print(inten.round(3).to_string(index=False))
    print(conf.to_string())

    # ---------------- fix: augmented training ----------------
    set_seed(42)
    after = train(FashionMLP(), Xtr, ytr, epochs=EPOCHS, seed=42, augment_fn=augment)
    res_a, preds_a = evaluate_suite(after, Xte, yte)

    comp = res_b.rename(columns={"accuracy": "before"})
    comp["after"] = res_a.accuracy
    comp["delta_pp"] = (comp.after - comp.before) * 100
    comp.round(4).to_csv(RESULTS_DIR / "task5_before_after.csv", index=False)
    print(comp.round(4).to_string(index=False))

    pc_a = per_class(preds_a, yte)
    pc_a.round(4).to_csv(RESULTS_DIR / "task5_error_slices_per_class_after.csv", index=False)
    print(pc_a.round(3).to_string(index=False))
    save_json({
        "worst_slice_before": comp.loc[comp.before.idxmin(), "slice"],
        "worst_acc_before": round(float(comp.before.min()), 4),
        "worst_slice_after": comp.loc[comp.after.idxmin(), "slice"],
        "worst_acc_after": round(float(comp.after.min()), 4),
        "mean_corrupted_acc_before": round(float(comp.before[1:].mean()), 4),
        "mean_corrupted_acc_after": round(float(comp.after[1:].mean()), 4),
    }, "task5_summary.json")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(comp))
    ax.bar(x - 0.2, comp.before * 100, 0.4, label="before (plain training)", color="#c0392b")
    ax.bar(x + 0.2, comp.after * 100, 0.4, label="after (augmented training)", color="#2a6fbb")
    ax.set_xticks(x, comp.slice, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("test accuracy, %")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2)
    ax.set_title("Task 5 - Project model (lab03 FashionMLP): corruption test before / after hardening")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task5_before_after.png", dpi=150)


if __name__ == "__main__":
    main()
