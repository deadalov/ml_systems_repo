"""Task 6: retraining trigger policy.
Retrain when EITHER
  (a) an input-drift alert is raised on 3 consecutive days, OR
  (b) accuracy on labelled feedback drops by more than 5 percentage points
      below the released model's accuracy (model/metadata.json, fixed-1000 accuracy).
Input: a list of daily records {day, drift_alert: bool, accuracy: float | None}."""
import json
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
CONSECUTIVE_DRIFT_DAYS = 3
MAX_ACCURACY_DROP = 0.05


def baseline_accuracy():
    return json.loads((LAB / "model" / "metadata.json").read_text())["accuracy_fixed_1000"]


def evaluate(daily, baseline=None):
    """Returns one decision per day; the first day that meets a rule triggers retraining."""
    baseline = baseline_accuracy() if baseline is None else baseline
    streak, decisions = 0, []
    for d in daily:
        streak = streak + 1 if d.get("drift_alert") else 0
        acc = d.get("accuracy")
        drop = (baseline - acc) if acc is not None else None
        reasons = []
        if streak >= CONSECUTIVE_DRIFT_DAYS:
            reasons.append(f"drift alert {streak} consecutive days (>= {CONSECUTIVE_DRIFT_DAYS})")
        if drop is not None and drop > MAX_ACCURACY_DROP:
            reasons.append(f"accuracy {acc:.3f} is {drop*100:.1f} pp below baseline "
                           f"{baseline:.3f} (> {MAX_ACCURACY_DROP*100:.0f} pp)")
        decisions.append({"day": d["day"], "drift_alert": bool(d.get("drift_alert")),
                          "drift_streak": streak, "accuracy": acc,
                          "accuracy_drop_pp": None if drop is None else round(drop * 100, 2),
                          "retrain": bool(reasons), "reasons": reasons})
    return decisions
