"""Task 1 [15]: accuracy of the baseline CNN under Gaussian noise, blur and
brightness changes. Output: results/task1_corruptions.csv + figure."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (LAB_DIR, RESULTS_DIR, FIG_DIR, SmallCNN, load_mnist, train,
                    accuracy, gaussian_noise, gaussian_blur, brightness, set_seed)

MODEL_DIR = LAB_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

SIGMAS = [0, 0.05, 0.1, 0.2]
RADII = [0, 1, 2]
FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5]


def get_baseline():
    path = MODEL_DIR / "cnn_baseline.pt"
    Xtr, ytr, _, _ = load_mnist()
    set_seed(42)
    model = SmallCNN()
    if path.exists():
        model.load_state_dict(torch.load(path))
        model.eval()
    else:
        train(model, Xtr, ytr, epochs=8)
        torch.save(model.state_dict(), path)
    return model


def main():
    set_seed(42)
    _, _, Xte, yte = load_mnist()
    model = get_baseline()

    rows = []
    for s in SIGMAS:
        rows.append(("gaussian_noise", "sigma", s, accuracy(model, gaussian_noise(Xte, s), yte)))
    for r in RADII:
        rows.append(("blur", "radius", r, accuracy(model, gaussian_blur(Xte, r), yte)))
    for f in FACTORS:
        rows.append(("brightness", "factor", f, accuracy(model, brightness(Xte, f), yte)))
    df = pd.DataFrame(rows, columns=["corruption", "param", "severity", "accuracy"])
    df.round(4).to_csv(RESULTS_DIR / "task1_corruptions.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (name, xlabel) in zip(axes, [("gaussian_noise", "noise sigma"),
                                          ("blur", "blur radius"),
                                          ("brightness", "brightness factor")]):
        d = df[df.corruption == name]
        ax.plot(d.severity, d.accuracy * 100, marker="o", color="#2a6fbb")
        for x, yv in zip(d.severity, d.accuracy * 100):
            ax.annotate(f"{yv:.1f}", (x, yv), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8)
        ax.set_title(name.replace("_", " ").capitalize())
        ax.set_xlabel(xlabel)
        ax.set_ylabel("test accuracy, %")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
    fig.suptitle("Task 1 - CNN accuracy vs corruption severity (MNIST test set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task1_robustness_curves.png", dpi=150)

    # example images
    fig, axes = plt.subplots(1, 6, figsize=(10, 2))
    x0 = Xte[:1]
    examples = [("clean", x0), ("noise 0.2", gaussian_noise(x0, 0.2)),
                ("blur 1", gaussian_blur(x0, 1)), ("blur 2", gaussian_blur(x0, 2)),
                ("bright 0.5", brightness(x0, 0.5)), ("bright 1.5", brightness(x0, 1.5))]
    for ax, (t, im) in zip(axes, examples):
        ax.imshow(im[0, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task1_corruption_examples.png", dpi=150)


if __name__ == "__main__":
    main()
