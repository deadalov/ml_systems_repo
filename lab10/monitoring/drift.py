"""Task 6: drift detection on logged requests.
Feature monitored: per-image mean pixel intensity (logged as `input_mean`, in [0, 1]).
Reference: the same feature on all 60,000 training images (model/reference_stats.npz).
Tests:
  - two-sample Kolmogorov-Smirnov test (scipy.stats.ks_2samp)  -> alert if p < 0.01
  - Population Stability Index, 10 quantile bins of the reference -> alert if PSI > 0.2
Alerts are appended to logs/alerts.jsonl.
CLI:  python lab10/monitoring/drift.py [--window 300] [--by-day]"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

LAB = Path(__file__).resolve().parents[1]
REFERENCE = LAB / "model" / "reference_stats.npz"
LOG_DIR = LAB / "logs"
KS_P_THRESHOLD = 0.01
PSI_THRESHOLD = 0.2
MIN_SAMPLES = 50


def load_reference():
    return np.load(REFERENCE)["image_mean"]


def psi(reference, current, bins=10, eps=1e-6):
    """PSI = sum (cur% - ref%) * ln(cur% / ref%), bins = deciles of the reference."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct, cur_pct = np.clip(ref_pct, eps, None), np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def check(current, reference=None, window_name="recent"):
    reference = load_reference() if reference is None else reference
    current = np.asarray(current, dtype=np.float64)
    if len(current) < MIN_SAMPLES:
        return {"window": window_name, "n": int(len(current)), "status": "not_enough_data"}
    ks = ks_2samp(reference, current)
    p = psi(reference, current)
    alert = bool(ks.pvalue < KS_P_THRESHOLD or p > PSI_THRESHOLD)
    reasons = []
    if ks.pvalue < KS_P_THRESHOLD:
        reasons.append(f"KS p={ks.pvalue:.2e} < {KS_P_THRESHOLD}")
    if p > PSI_THRESHOLD:
        reasons.append(f"PSI={p:.3f} > {PSI_THRESHOLD}")
    return {"window": window_name, "n": int(len(current)),
            "ref_mean": float(reference.mean()), "cur_mean": float(current.mean()),
            "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "psi": p,
            "alert": alert, "reasons": reasons}


def write_alert(result, log_dir=LOG_DIR):
    rec = {"alert_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "type": "INPUT_DRIFT", "severity": "warning", **result}
    with open(Path(log_dir) / "alerts.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[ALERT] input drift in window '{result['window']}': {'; '.join(result['reasons'])}")
    return rec


def read_requests(log_dir=LOG_DIR):
    return pd.read_json(Path(log_dir) / "requests.jsonl", lines=True, convert_dates=False)


def run(window=300, by_day=False, log_dir=LOG_DIR):
    df = read_requests(log_dir)
    ref = load_reference()
    results = []
    if by_day:
        df["day"] = df["time"].astype(str).str[:10]
        for day, g in df.groupby("day", sort=True):
            r = check(g.input_mean.values, ref, window_name=day)
            results.append(r)
    else:
        results.append(check(df.input_mean.values[-window:], ref, window_name=f"last_{window}"))
    for r in results:
        if r.get("alert"):
            write_alert(r, log_dir)
        else:
            print(f"[ok] window '{r['window']}': n={r['n']} "
                  f"KS p={r.get('ks_p', float('nan')):.3g} PSI={r.get('psi', float('nan')):.3f}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--by-day", action="store_true")
    a = ap.parse_args()
    run(a.window, a.by_day)
