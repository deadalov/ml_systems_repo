"""Task 6 [15]: estimate energy and carbon of one training run and one inference run
with CodeCarbon (offline mode, country = Poland).
- training run: FashionCNN, 12,000 images, 3 epochs (same as the benchmarked model)
- inference run: the full 10,000-image test set, batch 64, plus single-sample inference
  of all 10,000 images (batch 1) for comparison
Output: results/task6_energy_carbon.csv + figure."""
import logging
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import time

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from codecarbon import OfflineEmissionsTracker

from common import (RESULTS_DIR, FIG_DIR, DEFAULT_THREADS, get_model, train_model,
                    load_fashion_mnist, save_json)

COUNTRY = "POL"


def tracked(name, fn):
    tracker = OfflineEmissionsTracker(country_iso_code=COUNTRY, project_name=name,
                                      measure_power_secs=1, save_to_file=False,
                                      log_level="error")
    tracker.start()
    t0 = time.perf_counter()
    out = fn()
    dur = time.perf_counter() - t0
    kg = tracker.stop()
    d = tracker.final_emissions_data
    return out, {
        "run": name, "duration_s": dur,
        "energy_kwh": d.energy_consumed, "cpu_energy_kwh": d.cpu_energy,
        "ram_energy_kwh": d.ram_energy, "cpu_power_w": d.cpu_power, "ram_power_w": d.ram_power,
        "emissions_kgco2eq": kg, "carbon_intensity_g_per_kwh": (kg / d.energy_consumed * 1000)
        if d.energy_consumed else None,
        "cpu_model": d.cpu_model, "tracking_mode": d.tracking_mode, "country": d.country_name,
    }


def main():
    logging.getLogger("codecarbon").setLevel(logging.ERROR)
    torch.set_num_threads(DEFAULT_THREADS)
    _, _, Xte, _ = load_fashion_mnist()
    rows = []

    model, r = tracked("training_3_epochs", lambda: train_model(epochs=3))
    rows.append(r)

    def infer_batched():
        with torch.inference_mode():
            for i in range(0, len(Xte), 64):
                model(Xte[i:i + 64])
    _, r = tracked("inference_10k_batch64", infer_batched)
    rows.append(r)

    def infer_single():
        with torch.inference_mode():
            for i in range(len(Xte)):
                model(Xte[i:i + 1])
    _, r = tracked("inference_10k_batch1", infer_single)
    rows.append(r)

    df = pd.DataFrame(rows)
    df["energy_wh"] = df.energy_kwh * 1000
    df["emissions_g"] = df.emissions_kgco2eq * 1000
    df["energy_per_image_mj"] = df.energy_kwh * 3.6e9 / [12000 * 3, 10000, 10000]  # mJ per image processed
    df.to_csv(RESULTS_DIR / "task6_energy_carbon.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[["run", "duration_s", "cpu_power_w", "ram_power_w", "energy_wh", "emissions_g",
              "carbon_intensity_g_per_kwh", "energy_per_image_mj", "tracking_mode"]].round(5).to_string(index=False))

    tr = df.iloc[0]
    inf = df.iloc[1]
    save_json({
        "training_energy_wh": float(tr.energy_wh), "training_emissions_g": float(tr.emissions_g),
        "inference_batch64_energy_wh": float(inf.energy_wh),
        "inference_batch64_emissions_g": float(inf.emissions_g),
        "training_to_inference_energy_ratio": float(tr.energy_wh / inf.energy_wh),
        "inference_runs_to_match_training": float(tr.energy_wh / inf.energy_wh),
        "cpu_model_detected": str(tr.cpu_model), "tracking_mode": str(tr.tracking_mode),
        "carbon_intensity_g_per_kwh": float(tr.carbon_intensity_g_per_kwh),
    }, "task6_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = ["training\n(3 epochs, 36k img)", "inference\n10k, batch 64", "inference\n10k, batch 1"]
    axes[0].bar(labels, df.energy_wh, color=["#c0392b", "#2a6fbb", "#85c1e9"])
    axes[0].set_ylabel("energy, Wh (estimated)")
    axes[0].set_title("Energy per run")
    axes[1].bar(labels, df.emissions_g, color=["#c0392b", "#2a6fbb", "#85c1e9"])
    axes[1].set_ylabel("g CO2-eq (estimated, Poland grid)")
    axes[1].set_title("Carbon per run")
    for ax, col in zip(axes, ["energy_wh", "emissions_g"]):
        for i, v in enumerate(df[col]):
            ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Task 6 - CodeCarbon estimates (no power meter: CPU-load x default 4 W/thread + RAM model)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task6_energy_carbon.png", dpi=150)


if __name__ == "__main__":
    main()
