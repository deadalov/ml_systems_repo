# Retraining Trigger Policy (Task 6)

Implemented in `monitoring/retrain_policy.py`, tested in `tests/test_monitoring.py`, demonstrated in `scripts/simulate_drift.py`.

## Signals
| Signal | How it is measured | Threshold |
|---|---|---|
| Input drift | Daily KS test (`scipy.stats.ks_2samp`) and PSI (10 decile bins) of per-image mean pixel intensity, logged requests vs. 60,000 training images | alert if **KS p < 0.01** or **PSI > 0.2** |
| Accuracy | Accuracy on labelled feedback of the day (in production: a labelled sample of requests reviewed by people) | baseline = 91.7% (released model on the fixed 1,000 images) |

## Trigger rule
Retraining is triggered when **either** condition holds:
1. **A drift alert on 3 consecutive days.** One alert can be a false alarm, for example a single unusual batch of uploads. Three days in a row means the input population has really changed.
2. **Accuracy drops by more than 5 percentage points below the baseline**, i.e. below 86.7%. This fires immediately, without waiting for drift, because a quality drop is the thing we actually care about.

## What happens after a trigger
1. Open a retraining ticket with the alert records (`logs/alerts.jsonl`, `logs/retrain_decisions.jsonl`).
2. Collect and label recent production inputs (from the drifted period). Add them to the training set and keep the original data.
3. Retrain with the same script (`scripts/train_and_export.py`) and produce a new version number and metadata.
4. The new model must pass CI: unit, API and regression tests on the fixed 1,000 images, plus a new test set from the drifted period.
5. Deploy as a canary to a small share of traffic. Compare it with the current model, then promote it or roll back.
6. Update the drift reference (`model/reference_stats.npz`) to the new training data.

## Demonstration result
- 6 simulated days, 300 requests per day. Days 3–6 use inputs that are 0.15 brighter.
- Drift alerts fire on days 3, 4, 5 and 6 (PSI 3.1–4.2, KS p < 10⁻⁴⁵).
- **Retraining is triggered on 2026-12-05**, the 3rd consecutive alert day.
- Accuracy dropped by only 1–4 pp, so the accuracy rule did not fire. The drift rule caught the change before quality fell below the 5 pp limit.
