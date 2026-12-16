# Individual Project Proposal — On-Device Clothing Classifier

**Student:** Abdulla Kaldybek · **Student ID:** 73687 · **Programme:** Computer Engineering (AI), Vistula University
**Course:** ML Systems (Reddi) · **Date:** December 2026 · **Approval:** ☐ approved ☐ changes requested — instructor: ____________

## 1. Problem
A second-hand clothing marketplace app should **suggest the product category automatically** when a seller photographs an item. This saves typing and reduces mis-labelled listings.

The classifier must run **on the phone** (offline, private, no server cost), so it has hard latency and size limits. The project is to build the classifier and make it meet those limits **without losing more than 1 percentage point of accuracy**.

## 2. Dataset
- **Fashion-MNIST**: 70,000 grayscale 28×28 images in 10 clothing classes. It has a fixed train/test split (60,000 / 10,000) and an MIT licence.
  - Split: 55,000 train / 5,000 validation (seed 42) / 10,000 test.
  - The validation set is used for early stopping and for calibrating quantization. The test set is used **once**, for the final report.
- **Robustness check set**: test images with shifts of ±3 px, noise and brightness changes, as in Lab 11. Phone photos are not perfectly centred.
- **Known limitation:** Fashion-MNIST is centred and grayscale, unlike real photos. The project tests the *systems* pipeline (training → compression → deployment). It does not claim real-photo accuracy.

## 3. Success metrics
| Metric | Target |
|---|---|
| Test accuracy (10 classes) | **≥ 90%**, and ≤ 1 pp below the FP32 teacher/baseline |
| Macro-F1 / worst-class recall | macro-F1 ≥ 0.89; *Shirt* recall (the weakest class) ≥ 65% |
| Robust accuracy (3 px shift) | ≥ 75% (baseline MLP in Lab 11: 24.6%) |

## 4. Deployment constraints
| Constraint | Limit | Current baseline (FashionCNN FP32, measured in Labs 9–10) |
|---|---|---|
| Latency per image (p95, CPU, batch 1) | **≤ 50 ms** | p95 0.25 ms offline, 3.2 ms through the API |
| Model size on disk | **≤ 5 MB** | 0.83 MB (206,922 parameters) |
| Runtime | CPU only, ONNX Runtime, no GPU | ONNX 4.1× faster than PyTorch at batch 1 (Lab 9) |

**Why a bigger model is needed.** The small baseline already meets the limits, so the project's real question is the reverse: how much accuracy a **larger, better model** can keep after it is compressed to fit the same budget.

## 5. Planned optimization
1. **Teacher.** Train a larger CNN (e.g. a ResNet-8-style network with BatchNorm and augmentation; about 1–2 M parameters, about 5–8 MB in FP32) with the Lab 6 YAML pipeline. Expected accuracy: about 93%. It is too big for the 5 MB limit.
2. **Knowledge distillation (main technique).** Train a compact student (FashionCNN-size, < 1 MB) on soft teacher targets (temperature T ≈ 4, α ≈ 0.7). Goal: a student that beats the 90.7% baseline trained alone.
3. **Post-training INT8 quantization** of the student (static, calibrated on 1,000 validation images; export to ONNX Runtime). Expected: about 4× smaller (~0.2 MB) and faster, with < 0.5 pp accuracy loss.
4. **Optional:** magnitude pruning (30–50%) of the teacher, to compare "prune + quantize" with "distil + quantize".

## 6. Evaluation and deliverables
- **Measurements:**
  - Every variant is tracked in MLflow: FP32 teacher, baseline student, distilled student, INT8 student, (pruned).
  - Accuracy, macro-F1, size and p50/p95/p99 latency are measured with the Lab 9 benchmark protocol.
  - A trade-off table and an accuracy-vs-size plot summarise the results.
- **Deliverables:**
  - the best model that satisfies all constraints, deployed in the Lab 10 FastAPI/CI setup;
  - a model card with robustness and limitations (Lab 11);
  - the code in `deadalov/ml_systems_repo`.

**Plan:**
- week 1: teacher;
- week 2: distillation;
- week 3: quantization and benchmarks;
- week 4: deployment, report.

**Risk:** if distillation gives < 0.5 pp gain, the fallback is quantization-aware training of the baseline.
