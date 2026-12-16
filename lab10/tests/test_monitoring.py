"""Unit tests for drift detection and the retraining policy."""
import numpy as np

from monitoring.drift import check, load_reference, psi
from monitoring.retrain_policy import evaluate


def test_psi_zero_for_identical_distribution():
    ref = load_reference()
    assert psi(ref, ref) < 1e-6


def test_no_alert_on_training_like_sample():
    ref = load_reference()
    sample = np.random.RandomState(0).choice(ref, 300, replace=False)
    r = check(sample, ref)
    assert r["alert"] is False


def test_alert_on_shifted_sample():
    ref = load_reference()
    sample = np.clip(np.random.RandomState(1).choice(ref, 300) + 0.15, 0, 1)
    r = check(sample, ref)
    assert r["alert"] is True and r["ks_p"] < 0.01 and r["psi"] > 0.2


def test_not_enough_data():
    assert check(np.zeros(10))["status"] == "not_enough_data"


def test_retrain_after_three_consecutive_drift_days():
    days = [{"day": f"d{i}", "drift_alert": a, "accuracy": 0.91}
            for i, a in enumerate([False, True, True, False, True, True, True])]
    dec = evaluate(days, baseline=0.91)
    assert [d["retrain"] for d in dec] == [False, False, False, False, False, False, True]


def test_retrain_on_accuracy_drop_over_5pp():
    days = [{"day": "d1", "drift_alert": False, "accuracy": 0.87},   # -4 pp: ok
            {"day": "d2", "drift_alert": False, "accuracy": 0.85}]   # -6 pp: retrain
    dec = evaluate(days, baseline=0.91)
    assert [d["retrain"] for d in dec] == [False, True]
