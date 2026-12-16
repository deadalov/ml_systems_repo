"""Task 6: drift demonstration.
Sends real requests through the service (FastAPI TestClient, in-process) for 6 simulated days,
300 test images per day (test images 1000-9999, i.e. not the regression set):
  day 1-2 : normal images
  day 3-6 : drifted images - every pixel shifted up by +SHIFT (brighter, then clipped to 1),
            e.g. a new camera / different lighting
Then runs the drift monitor per day (KS + PSI), writes alerts to logs/alerts.jsonl and applies
the retraining policy. All evidence is written to lab10/logs/ and lab10/results/.
Run from the repository root: python lab10/scripts/simulate_drift.py"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
LOG_DIR = LAB / "logs"
PER_DAY = 300
SHIFT = 0.15
DAYS = [("2026-12-01", 0.0), ("2026-12-02", 0.0), ("2026-12-03", SHIFT),
        ("2026-12-04", SHIFT), ("2026-12-05", SHIFT), ("2026-12-06", SHIFT)]


def load_test_images():
    from torchvision import datasets
    te = datasets.FashionMNIST(root=str(LAB / "data"), train=False, download=True)
    return te.data.numpy()[1000:], te.targets.numpy()[1000:]


def main():
    LOG_DIR.mkdir(exist_ok=True)
    for f in ("requests.jsonl", "alerts.jsonl"):
        (LOG_DIR / f).unlink(missing_ok=True)
    os.environ["LOG_DIR"] = str(LOG_DIR)
    os.environ["SIMULATION_MODE"] = "1"

    from fastapi.testclient import TestClient
    from app.main import app
    from monitoring import drift, retrain_policy

    imgs, labels = load_test_images()
    rng = np.random.RandomState(42)
    daily = []
    with TestClient(app) as client:
        for d_i, (day, shift) in enumerate(DAYS):
            idx = rng.choice(len(imgs), PER_DAY, replace=False)
            correct = 0
            for k, i in enumerate(idx):
                x = np.clip(imgs[i] / 255.0 + shift, 0, 1)
                ts = f"{day}T{8 + k * 12 // PER_DAY:02d}:{(k * 7) % 60:02d}:00.000+00:00"
                r = client.post("/predict", json={"pixels": x.tolist()},
                                headers={"x-simulated-time": ts})
                correct += int(r.json()["predicted_class"] == labels[i])
            daily.append({"day": day, "shift": shift, "accuracy": correct / PER_DAY})

    # drift monitor per day -> alerts.jsonl
    results = drift.run(by_day=True, log_dir=LOG_DIR)
    by_day = {r["window"]: r for r in results}
    for d in daily:
        r = by_day[d["day"]]
        d.update({"n": r["n"], "input_mean": r["cur_mean"], "ks_p": r["ks_p"],
                  "psi": r["psi"], "drift_alert": r["alert"]})

    decisions = retrain_policy.evaluate(daily)
    for d, dec in zip(daily, decisions):
        d.update({"drift_streak": dec["drift_streak"], "accuracy_drop_pp": dec["accuracy_drop_pp"],
                  "retrain": dec["retrain"], "retrain_reasons": "; ".join(dec["reasons"])})
    df = pd.DataFrame(daily)
    df.to_csv(LAB / "results" / "drift_simulation.csv", index=False)
    with open(LOG_DIR / "retrain_decisions.jsonl", "w") as f:
        for dec in decisions:
            f.write(json.dumps(dec) + "\n")
    pd.set_option("display.width", 250)
    print(df.drop(columns=["retrain_reasons"]).round(4).to_string(index=False))
    for dec in decisions:
        if dec["retrain"]:
            print(f"RETRAIN TRIGGERED on {dec['day']}: {'; '.join(dec['reasons'])}")
            break

    # figure
    req = pd.read_json(LOG_DIR / "requests.jsonl", lines=True, convert_dates=False)
    req["day"] = req.time.astype(str).str[:10]
    ref = drift.load_reference()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(ref, bins=50, density=True, alpha=0.5, color="gray", label="training reference")
    axes[0].hist(req[req.day == DAYS[0][0]].input_mean, bins=30, density=True, alpha=0.6,
                 color="#2a6fbb", label=f"{DAYS[0][0]} (normal)")
    axes[0].hist(req[req.day == DAYS[-1][0]].input_mean, bins=30, density=True, alpha=0.6,
                 color="#c0392b", label=f"{DAYS[-1][0]} (+{SHIFT} shift)")
    axes[0].set_xlabel("per-image mean pixel intensity")
    axes[0].set_title("Input distribution")
    axes[0].legend(fontsize=7)
    x = np.arange(len(df))
    axes[1].bar(x, df.psi, color=["#c0392b" if a else "#2a6fbb" for a in df.drift_alert])
    axes[1].axhline(0.2, color="black", ls="--", lw=1, label="PSI alert threshold 0.2")
    axes[1].set_xticks(x, [d[5:] for d in df.day])
    axes[1].set_title("Daily PSI (red = alert)")
    axes[1].legend(fontsize=7)
    axes[2].plot(x, df.accuracy * 100, marker="o", color="#2a6fbb", label="daily accuracy (labelled feedback)")
    base = retrain_policy.baseline_accuracy() * 100
    axes[2].axhline(base, color="gray", ls="--", lw=1, label=f"baseline {base:.1f}%")
    axes[2].axhline(base - 5, color="#c0392b", ls=":", lw=1, label="baseline - 5 pp (retrain)")
    trig = df.index[df.retrain]
    if len(trig):
        axes[2].axvline(trig[0], color="#7d3c98", lw=2, alpha=0.4, label=f"retrain triggered {df.day[trig[0]]}")
    axes[2].set_xticks(x, [d[5:] for d in df.day])
    axes[2].set_ylabel("accuracy, %")
    axes[2].set_title("Accuracy and retraining trigger")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Task 6 - Simulated drift: days 3-6 inputs shifted by +{SHIFT}")
    fig.tight_layout()
    fig.savefig(LAB / "results" / "figures" / "drift_simulation.png", dpi=150)


if __name__ == "__main__":
    main()
