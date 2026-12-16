# Lab 10: Deployment and MLOps

**Reading:** Reddi Ch. 13 ML Operations (MLOps lifecycle; §13.3 key components: CI/CD pipelines and monitoring).

**Individual project milestone — deployed prototype:** the Fashion-MNIST classifier from lab03/lab09 now runs as a validated FastAPI service. It is tested in CI, load-tested with Locust, and monitored for drift.

## Structure and how to run

```
lab10/
├── app/            main.py (FastAPI), model.py (schema, validation, preprocessing), request_log.py
├── model/          fashion_cnn.pt, metadata.json, reference_stats.npz   <- final artifact
├── monitoring/     drift.py (KS + PSI, alerts), retrain_policy.py
├── scripts/        train_and_export.py, load_test.py, simulate_drift.py
├── tests/          unit / API / regression / monitoring tests + fixtures/test_1000.npz
├── logs/           requests.jsonl, alerts.jsonl, retrain_decisions.jsonl  (drift demo evidence)
├── results/        load-test tables, drift simulation table, figures/
├── locustfile.py, requirements.txt, Dockerfile (optional)
└── report/         README.md, retraining_policy.md, technical_debt.md
```

```bash
cd lab10
pip install -r requirements.txt
uvicorn app.main:app --port 8000          # start the service
pytest tests -v                           # 33 tests
pip install locust && python scripts/load_test.py     # Task 4 (~2.5 min)
python scripts/simulate_drift.py          # Task 6 demo
```

Example request:

```bash
curl -s localhost:8000/health
python -c "import json;print(json.dumps({'pixels':[[0.0]*28]*28}))" | \
  curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @-
```

---

## Task 1 — Final model artifact and schemas

| | |
|---|---|
| **Model** | `FashionCNN` (lab03 architecture), retrained on the **full 60,000** Fashion-MNIST training images, 5 epochs, Adam, seed 42 |
| **Artifact** | `model/fashion_cnn.pt` (state dict, 0.8 MB) and `model/metadata.json` (version 1.0.0, SHA-256 of the weights, schemas, accuracy, threshold). CI checks the SHA-256 before testing |
| **Accuracy** | **90.73%** on the full test set (10,000 images); **91.7%** on the fixed 1,000-image regression set |
| **Input schema** | `{"pixels": [[...28 floats...] × 28]}`: one **28×28 grayscale image, float32, normalised to [0, 1]** (raw pixel / 255). The service then standardises with mean 0.2860 / std 0.3530, exactly as in training |
| **Output schema** | `{"predicted_class": int, "label": str, "confidence": float, "probabilities": [10 floats, sum = 1], "model_version": "1.0.0"}` |

**Regression threshold:** the repository has no lab08 folder, so the threshold uses the accuracy of this released model on the fixed 1,000 images: **0.917 − 0.02 = 0.897**.

## Task 2 — FastAPI service (`app/main.py`)

- **The model is loaded once at startup** in the FastAPI `lifespan` hook. `test_model_loaded_once` checks that the load counter stays at 1 after many requests.
- **`POST /predict`** returns the 10 class probabilities, the predicted class, its label and the confidence.
- **`GET /health`** returns `{"status": "ok", "model_loaded": true, "model_version": "1.0.0", ...}`.
- **Validation.** Every bad input returns **HTTP 400** with a readable message. FastAPI's default 422 is overridden. Example responses:

| Input | Response (400) |
|---|---|
| 10×10 image | `image must have 28 rows, got 10` |
| row with 29 values | `row 27 must have 28 values, got 29` |
| raw 0–255 pixels | `pixel values must be in [0.0, 1.0] (raw/255); got min=255, max=255` |
| NaN | `pixel values must be finite (no NaN or Inf)` |
| strings | `all pixel values must be numbers` |
| missing field / broken JSON | `invalid request body` + details |

- **One thread per request.** `torch.set_num_threads(1)` is set inside the service. The Lab 9 thread-scaling experiment showed that oversubscribing 2 cores makes inference slower, and the server already runs requests in parallel.

## Task 3 — Tests (pytest, 33 tests)

| File | What it checks |
|---|---|
| `tests/test_preprocessing.py` (14) | shape, dtype, standardisation values; single-image vs. batch preprocessing give identical tensors; 8 invalid inputs plus NaN raise `InputError`; input hash is deterministic |
| `tests/test_api.py` (11) | `TestClient`: `/health`; valid `/predict` (probabilities sum to 1, confidence = max); a known image is classified correctly; 5 bad payloads + broken JSON → 400; model loaded once; every request is logged with all required fields |
| `tests/test_regression.py` (2) | **accuracy on the fixed 1,000 test images ≥ 0.897** (the model scores 0.917); predictions through HTTP equal offline predictions |
| `tests/test_monitoring.py` (6) | PSI = 0 for identical data; no alert on a training-like sample; alert on a shifted sample; retraining after 3 consecutive drift days; retraining on > 5 pp accuracy drop |

The 1,000 regression images are committed as `tests/fixtures/test_1000.npz`, so CI needs no dataset download and the test set can never change silently.

## Task 4 — Locust load test

Setup:
- 1 uvicorn worker on the 2-vCPU VM from Lab 9;
- Locust `FastHttpUser` with no wait time, so *users = concurrent requests in flight*;
- 30 s per level, 50 warm-up requests first, random images from the fixed set.

Locust's own CSV rounds percentiles to whole milliseconds, so exact per-request latencies were collected with a Locust event hook. Locust's rounded values are also kept in `results/load_test.csv`.

| Concurrency | Requests | Failures | Throughput, req/s | **p50, ms** | **p95, ms** | **p99, ms** | Server-side p50, ms |
|---|---|---|---|---|---|---|---|
| 1 | 13,356 | 0 | 445 | **2.05** | **3.25** | **4.11** | 0.55 |
| 10 | 14,833 | 0 | 494 | **19.8** | **30.3** | **36.5** | 7.0 |
| 50 | 10,481 | 0 | 349 | **144.5** | **190.4** | **216.0** | 12.3 |
| 100 | 10,675 | 0 | 355 | **280.0** | **397.8** | **472.4** | 11.4 |

"Server-side" = validation + preprocessing + model time inside `/predict`, taken from `logs/requests.jsonl`.

![load test](../results/figures/load_test.png)

**Comparison with Lab 9 offline numbers.** Lab 9 measured pure model inference at p50 = 0.154 ms, p95 = 0.247 ms, p99 = 0.348 ms.

- **Concurrency 1:**
  - End-to-end p50 is **2.05 ms, about 13× the offline model time**.
  - Inside the server, validation + preprocessing + model take only 0.55 ms.
  - The other ~1.5 ms is HTTP, JSON parsing of 784 numbers, pydantic, logging and the Python event loop.
  - Online serving cost is dominated by everything *around* the model, not the model itself.
- **10 to 100 users:**
  - Throughput is flat at about **350–500 req/s**: the single worker on 2 vCPUs is saturated. Locust itself runs on the same 2 cores, which lowers this ceiling.
  - Latency grows almost linearly with the number of users, exactly as **Little's law** predicts: latency ≈ concurrency / throughput. For example, 100 / 355 req/s ≈ 282 ms, against 280 ms measured.
  - More than 90% of the latency at 50–100 users is **queueing**: requests wait for a free CPU.
  - The server-side time also rises (0.55 → ~11 ms) because concurrent requests compete for the GIL and the cores.
- **No request failed** at any level, but at 100 users the p99 of 472 ms would break a typical 100 ms latency SLO.
- **To scale:**
  - run more uvicorn workers or replicas on more cores;
  - batch concurrent requests on the server (Lab 9: batching raised throughput about 2×);
  - use ONNX Runtime (Lab 9: about 4× faster inference);
  - use a cheaper input format, e.g. base64 bytes instead of JSON floats.

## Task 5 — GitHub Actions CI

Workflow: [`.github/workflows/lab10-ci.yml`](../../.github/workflows/lab10-ci.yml).
- **Trigger:** every push, every pull request, and manual runs.
- **Steps:**
  1. Ubuntu, Python 3.11, pip cache.
  2. `pip install -r lab10/requirements.txt` (CPU PyTorch).
  3. Check the model weights against the SHA-256 in `metadata.json`.
  4. `pytest tests -v`.
  5. Upload the JUnit XML report as an artifact.

| Run | Branch / commit | Result | Link |
|---|---|---|---|
| **Passing** | `main` @ `912ec33` | ✅ success, **33 passed** | [run 49858170237](https://github.com/deadalov/ml_systems_repo/actions/runs/49858170237) |
| **Deliberately failing** | `ci-failing-demo` @ `5072e6a` | ❌ failure, **1 failed, 32 passed** | [run 49858270886](https://github.com/deadalov/ml_systems_repo/actions/runs/49858270886) |

**The failing run.**
- The bug: in branch `ci-failing-demo` the input normalisation was changed on purpose from `MEAN, STD = 0.2860, 0.3530` to `0.5, 0.5`. This is a typical training/serving-skew bug.
- What still passed: all 32 unit, API and monitoring tests, because the service still answers correctly formatted responses.
- What failed: only the **regression test** — `accuracy on fixed 1000 = 0.8820, threshold = 0.8970` → `AssertionError`.
- So the accuracy gate is what protects production from a silently worse model. The `main` branch stays green; the demo branch is kept as evidence.

## Task 6 — Monitoring

**Request log.**
- Every `/predict` call appends one JSON line to `logs/requests.jsonl`, for example:

```json
{"time": "2026-12-01T08:00:00.000+00:00", "input_hash": "a1acb89c13b060eb", "prediction": 6,
 "confidence": 0.85948, "latency_ms": 10.5959, "input_mean": 0.494618, "model_version": "1.0.0"}
```

- Fields:
  - time (UTC);
  - input hash: SHA-256 of the float32 image, first 16 hex characters;
  - prediction, confidence and latency;
  - `input_mean`: the drift feature;
  - model version.
- Writes are protected by a lock, because requests run in a thread pool.

**Drift detection (`monitoring/drift.py`).**
- Feature: per-image mean pixel intensity.
- Reference: the same feature on all 60,000 training images.
- Two tests:
  - **KS test** (`scipy.stats.ks_2samp`) → alert if **p < 0.01**;
  - **PSI** with 10 decile bins → alert if **PSI > 0.2**.
- Alerts are written to `logs/alerts.jsonl`.

**Simulated drift (`scripts/simulate_drift.py`).**
- 6 days × 300 real requests through the service.
- Days 3–6: inputs shifted by **+0.15 brightness**, e.g. a new camera or different lighting.

| Day | Input shift | Mean intensity | KS p | PSI | Drift alert | Accuracy | Retrain? |
|---|---|---|---|---|---|---|---|
| 12-01 | 0 | 0.300 | 0.028 | 0.069 | – | 91.7% | no |
| 12-02 | 0 | 0.289 | 0.56 | 0.024 | – | 89.7% | no |
| 12-03 | +0.15 | 0.431 | 1.9e-53 | 3.21 | 🚨 | 88.3% | no (streak 1) |
| 12-04 | +0.15 | 0.432 | 1.2e-50 | 3.12 | 🚨 | 90.7% | no (streak 2) |
| 12-05 | +0.15 | 0.441 | 9.0e-56 | 4.16 | 🚨 | 88.7% | **YES — 3 consecutive drift days** |
| 12-06 | +0.15 | 0.424 | 4.1e-46 | 3.96 | 🚨 | 87.7% | yes |

![drift](../results/figures/drift_simulation.png)

**Evidence in the logs:**
- `logs/requests.jsonl`: 1,800 logged requests.
- `logs/alerts.jsonl`: 4 `INPUT_DRIFT` alerts, one per drifted day, e.g. `"reasons": ["KS p=1.86e-53 < 0.01", "PSI=3.205 > 0.2"]`.
- `logs/retrain_decisions.jsonl`: the policy decision for each day.

**Observation.**
- Drift was detected immediately, with PSI 15× over the threshold, but accuracy fell by only 1–4 pp. The model is fairly robust to a global brightness shift.
- Input drift is therefore an **early warning, not proof of degradation**, which is why the policy combines it with an accuracy rule.

**Retraining policy:**
- Trigger on **drift alerts for 3 consecutive days** or an **accuracy drop of more than 5 pp**.
- Full text: [`retraining_policy.md`](retraining_policy.md).
- In the demo, retraining is triggered on 2026-12-05.

**Hidden technical debt.** Two main sources, details in [`technical_debt.md`](technical_debt.md):
1. **Training/serving skew.** Preprocessing constants are hard-coded in the code instead of being read from the artifact. The failing CI run shows that such a bug passes 32 of 33 tests.
2. **Monitoring blind spots and a missing label feedback loop.** Only one input feature is watched: it misses shape, rotation or class-mix drift, and it alerts on harmless brightness drift. The accuracy rule has no real source of labels.

## Task 7 — Commit, Docker
- Everything is committed in `lab10/`, and the workflow is in `.github/workflows/lab10-ci.yml`.
- `Dockerfile` (optional): `python:3.11-slim`, installs the requirements, copies `app/` and `model/`, has a health check, and runs uvicorn on port 8000.
- **The Docker image was not built or run in this environment** (no Docker available). The service itself was run with uvicorn for the load test.
