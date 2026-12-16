# Lab 6: Training Pipelines and Project Proposal

**Reading:** Reddi Ch. 8 AI Training (system architecture, data loading, optimization, profiling, §8.7 optimization techniques); Ch. 5 §5.5 Model Development; Ch. 13 §13.3 MLOps Key Components.

## How to run

From the repository root:

```bash
pip install -r requirements.txt
python lab06/src/train.py --config lab06/configs/base.yaml                # one training run
python lab06/src/train.py --config lab06/configs/base.yaml --set optim.name=sgd optim.lr=0.02
python lab06/src/run_all.py                                               # every experiment (~75 min, 2 vCPU)
mlflow ui --backend-store-uri sqlite:///lab06/mlruns/mlflow.db            # browse all 22 runs
```

| File | Content |
|---|---|
| `configs/base.yaml` | **the single config object**: seed, data, model, optimizer, scheduler, grad accumulation, epochs, resume, checkpoint, MLflow |
| `src/pipeline.py` | config loading and `--set` overrides, data, model, optimizer/scheduler factories, training loop, checkpoint save/resume, MLflow logging |
| `src/train.py` | command-line entry point (Task 1) |
| `src/task2_profile.py` … `src/task7_resume.py` | Tasks 2–7 |
| `src/export_mlflow.py` | makes MLflow artifact paths portable, exports `results/mlflow_runs.csv` |
| `mlruns/` | MLflow store: `mlflow.db` (SQLite) and `artifacts/` |
| `results/` | study tables (CSV/JSON); figures are in `results/figures/` |
| `report/proposal.md` | **Task 8: individual project proposal** |

**Setup:**
- Data: Fashion-MNIST, 55,000 train / 5,000 validation (held out with seed 42) / 10,000 test.
- Machine: cloud VM with 2 vCPU (Intel Xeon 6), no GPU, so all "memory" numbers are CPU RAM.

---

## Task 1 — YAML-driven pipeline with checkpoints and MLflow

**Best model from Lab 3: the CNN.** `FashionCNN` (conv16 → conv32 → fc128 → fc10, 206,922 parameters) had the highest accuracy of the three architectures in lab03.

**One config object.** Everything is driven by `configs/base.yaml`. Any value can be overridden from the command line with dotted keys, e.g. `--set data.batch_size=256 scheduler.name=step`. All studies in this lab are just overrides of the same file.

**Reproducibility:**
- `seed: 42` seeds Python, NumPy and torch, plus a dedicated `torch.Generator` for DataLoader shuffling.
- Proof: the base run and the Task 5 `adam_cosine` run (identical configs, separate processes) give **identical** metrics (test 0.9199). The same holds for `batch_256` and `batch256_accum1` (0.8898).

**Checkpoints.** Every epoch writes `last.pt`, `epoch_N.pt` and `best.pt`. Each checkpoint contains:
- model, optimizer and scheduler state;
- epoch number and history;
- **all RNG states, including the DataLoader generator**. This is what makes resuming exact (Task 7).

**MLflow logging** (SQLite backend, experiment `lab06-fashion-cnn`, 22 runs; full list in `results/mlflow_runs.csv`):
- **params:** the whole flattened config (27 parameters);
- **metrics per epoch:** train/val loss and accuracy, learning rate, epoch time, throughput (samples/s), peak memory; **final:** test accuracy, test loss, best validation accuracy;
- **artifacts:** `config.yaml`, `history.json`, `curves.png`, and for the base run the checkpoint `checkpoint/best.pt`.

**Base run** (`base_adam_cosine`: Adam lr 1e-3, CosineAnnealingLR, batch 64, 10 epochs):

| Epoch | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|
| val acc | 86.2% | 89.8% | 90.5% | 91.9% | **92.0%** |
| lr | 1.0e-3 | 9.0e-4 | 6.5e-4 | 2.1e-4 | 2.4e-5 |

Test accuracy **91.99%**. Throughput is about 3,300–3,700 samples/s, and one epoch takes about 16 s.

## Task 2 — Profiling one epoch with `torch.profiler`

Each phase of the step is wrapped in `record_function`.

**Memory problem and fix.** Profiling the whole epoch (860 steps) in one go ran out of memory. The profiler therefore uses a schedule of 50-step cycles that **covers the whole epoch**, adding up the totals after each cycle.

| Phase | Profiler CPU time | **Share** | Wall-clock cross-check |
|---|---|---|---|
| Data loading (incl. PIL → tensor → normalize) | 7.73 s | **38.2%** | 38.1% |
| Forward pass (incl. loss) | 6.18 s | **30.6%** | 30.6% |
| Backward pass | 4.86 s | **24.0%** | 24.1% |
| Optimizer step (Adam + zero_grad) | 1.45 s | **7.2%** | 7.3% |

![profile](../results/figures/task2_profile_breakdown.png)

**Most expensive ops** (`results/task2_profiler_top_ops.csv`):
- the DataLoader `__next__` (26% of self CPU time);
- `max_pool2d_with_indices` (16%);
- `convolution_backward` (12%);
- `mkldnn_convolution` (9%).

**Observations:**
- **Data loading is the largest single phase.** Every sample goes through Python-level PIL decoding, `ToTensor` and `Normalize`, which is about 350 tiny ops per sample (`aten::copy_` alone is called 304k times).
- **The profiler exaggerates this phase.** Its per-op overhead hits these many small ops hardest. Measured without the profiler, the loader alone needs about 4.7 s per epoch (Task 3), i.e. **about 30% of an unprofiled 15.5 s epoch**. Still the biggest share.
- **The model's own compute (forward + backward) is about 55%.** Max-pooling is surprisingly expensive on CPU, more than the forward convolution.
- **The optimizer step is small (7%)** because the model has only 0.2 M parameters.

## Task 3 — `num_workers` study [0, 1, 2, 4, 8]

| num_workers | Loader alone, samples/s | **Training, samples/s** | Epoch time | vs. 0 |
|---|---|---|---|---|
| **0** | 11,645 | **3,540** | 15.5 s | 1.00× |
| 1 | 6,809 | 2,843 | 19.3 s | 0.80× |
| 2 | 12,484 | 2,805 | 19.6 s | 0.79× |
| 4 | 12,133 | 2,679 | 20.5 s | 0.76× |
| 8 | 12,721 | 2,989 | 18.4 s | 0.84× |

![workers](../results/figures/task3_num_workers.png)

**Bottleneck: the 2 CPU cores themselves, not I/O.** On this machine **more workers make training slower** (by 16–24%).
- **The loader alone is already ~3.3× faster than training** (11,600 vs. 3,540 samples/s). Training is limited by model compute.
- **Workers do not add CPU capacity; they compete for it.** With only 2 vCPUs, worker processes take the same two cores that PyTorch's intra-op threads need for forward and backward. They also add inter-process costs: pickling batches through shared memory and synchronisation.
- **One worker is the worst case for the loader alone** (6,800/s). The single worker's decoding plus the main process's un-pickling is slower than doing everything in-process.
- **Accuracy is identical for every setting** (val 86.16%). Thanks to the seeded sampler generator, the worker count changes only speed, not results.
- **Lesson.** `num_workers` helps when there are spare cores: on a laptop with 8+ cores, workers would hide the ~30% loading time found in Task 2. On a 2-core machine, the right setting is `num_workers=0`. Always measure — do not just copy `num_workers=8` from a GPU tutorial.

## Task 4 — Batch-size study [32, 64, 128, 256, 512], 5 epochs each

Adam lr 1e-3, no scheduler, the same learning rate for every batch size. Throughput is the mean of epochs 2–5.

| Batch | Updates / epoch | **Throughput, samples/s** | **Peak extra memory** (training) | Forward activations (analytic) | **Test acc after 5 epochs** |
|---|---|---|---|---|---|
| 32 | 1,719 | 2,941 | 19 MB | 5 MB | **91.1%** |
| 64 | 860 | 3,732 | 22 MB | 10 MB | 90.7% |
| 128 | 430 | 4,062 | 26 MB | 21 MB | 90.1% |
| 256 | 215 | 4,019 | 69 MB | 42 MB | 89.0% |
| 512 | 108 | **4,083** | **163 MB** | 83 MB | 88.2% |

![batch](../results/figures/task4_batch_size.png)

**How memory was measured.**
- In the 5-epoch runs, the peak process memory was set by the **validation pass** (fixed batch 1,000), which hides the effect of the training batch size.
- Training-only memory was therefore measured separately (`task4_memory_probe.py`): a fresh process per batch size, 30 training steps, RSS before vs. after.

**Trade-offs:**
- **Throughput:**
  - It rises by 38% from 32 to 128 as the fixed per-step costs (Python, optimizer step, op dispatch) are shared by more samples.
  - **It saturates at batch ≈ 128 (~4,050 samples/s).** Beyond that, the 2 cores are fully busy computing.
- **Memory:**
  - It grows linearly with the batch, at about 2× the forward activations, because backward also keeps their gradients.
  - Below 128 it is dominated by fixed buffers.
- **Accuracy:**
  - **It falls steadily with batch size**, from 91.1% to 88.2%.
  - With a fixed number of epochs and a fixed learning rate, batch 512 makes 16× fewer weight updates than batch 32, so it is simply less trained after 5 epochs.
  - Larger batches need a larger learning rate (linear scaling rule) or more epochs.
- **Best trade-off here: batch 64–128.** It gets nearly all of the throughput, low memory, and only a 0.4–1.0 pp accuracy cost vs. 32.

## Task 5 — LR schedules × optimizers, equal 10-epoch budget

- SGD + momentum 0.9, lr 0.02, vs. Adam, lr 1e-3. Batch 64, seed 42, 10 epochs for every run.
- Schedules:
  - StepLR: step 4, γ 0.1;
  - CosineAnnealingLR: T_max 10;
  - ReduceLROnPlateau: on validation loss, factor 0.1, patience 1.

| Optimizer | Schedule | Final val acc | Best val acc (epoch) | **Test acc** | Final train loss | Final lr |
|---|---|---|---|---|---|---|
| SGD+mom | StepLR | 91.82% | 92.04% (7) | 91.80% | 0.137 | 2e-4 |
| SGD+mom | Cosine | 92.08% | 92.12% (9) | 91.96% | 0.102 | 5e-4 |
| **SGD+mom** | **Plateau** | **92.16%** | **92.20% (8)** | **92.16%** | **0.097** | 2e-3 |
| Adam | StepLR | 91.42% | 91.48% (9) | 91.35% | 0.161 | 1e-5 |
| Adam | Cosine | 92.00% | 92.00% (10) | 91.99% | 0.132 | 2e-5 |
| Adam | Plateau | 91.10% | 91.72% (9) | 91.03% | 0.129 | 1e-3 |

![optim](../results/figures/task5_optim_sched.png)

**Findings:**
- **All six runs end within 1.2 pp of each other (91.0–92.2%).** On a small, well-conditioned problem the choice matters less than in large models.
- **Best: SGD + momentum with ReduceLROnPlateau (92.16% test).** Next come Adam + cosine (91.99%) and SGD + cosine (91.96%), which are effectively tied. SGD + momentum beats Adam clearly with StepLR (+0.45 pp) and Plateau (+1.1 pp).
- **Adam:**
  - **Faster at the start** (it reaches 90% val accuracy by epoch 3–4). Good for quick experiments.
  - **Cosine is its best schedule.** It lowers the lr smoothly and steadily improves until the last epoch.
- **StepLR cuts too hard for Adam.** Two ×0.1 drops leave Adam at lr 1e-5 for the last 2 epochs, and training almost stops (highest final loss, 0.161).
- **Plateau depends on noisy validation loss:**
  - For SGD it fired once (epoch 8, 0.02 → 0.002) at the right moment.
  - For Adam it **never fired**: validation loss kept making small new minima, so the lr stayed 1e-3, and validation accuracy oscillated (91.1% final vs. 91.7% best).
  - Plateau needs a sensible patience and threshold, or early stopping on top of it.
- **Recommendation for this model:** SGD + momentum with a decaying schedule (plateau or cosine) for the final model; Adam + cosine as a robust default that needs little tuning.

## Task 6 — Gradient accumulation (batch 64 × 4 steps ≈ batch 256)

- `optim.grad_accum_steps=4`: the loss is divided by 4, and `optimizer.step()` runs every 4 micro-batches.
- Both runs see **the same sample order**: the seeded sampler draws the same permutation, so 4 consecutive micro-batches of 64 are exactly one batch of 256. Adam lr 1e-3, 5 epochs.

| Epoch | Train loss, batch 256 | Train loss, 64 × 4 | \|Δ loss\| | Val acc, 256 | Val acc, 64 × 4 | \|Δ\| pp |
|---|---|---|---|---|---|---|
| 1 | 0.5836 | 0.5837 | 0.0001 | 84.46% | 84.40% | 0.06 |
| 2 | 0.3745 | 0.3756 | 0.0011 | 85.96% | 85.84% | 0.12 |
| 3 | 0.3201 | 0.3210 | 0.0009 | 88.82% | 88.76% | 0.06 |
| 4 | 0.2957 | 0.2954 | 0.0002 | 89.14% | 89.20% | 0.06 |
| 5 | 0.2696 | 0.2694 | 0.0002 | 89.14% | 88.94% | 0.20 |

Test accuracy: 88.98% (batch 256) vs. 88.80% (64 × 4).

![accum](../results/figures/task6_grad_accum.png)

**Training behaviour is the same.** Loss curves overlap, with a maximum difference of 0.001, and accuracy differs by ≤ 0.2 pp.

**Why it is not bit-for-bit identical.** Floating-point summation order differs: one mean over 256 samples vs. four means over 64 that are then added. These tiny differences grow slowly over hundreds of Adam steps. The model has no BatchNorm; with BatchNorm, accumulation would **not** be equivalent, because its statistics are computed per micro-batch.

**Cost.** Speed is similar (~4,000 samples/s), and the activation memory is that of batch 64. Accumulation trades nothing but the update frequency, which is why it is used to fit large effective batches into small memory.

## Task 7 — Interrupt at epoch 3 and resume

Three runs, Adam + cosine (so the scheduler state matters), 6 epochs:
- **reference:** 6 epochs without interruption;
- **run A:** simulated crash after epoch 3 (`train.stop_after_epoch=3`; the MLflow run is marked `KILLED`);
- **run B:** `train.resume_from=lab06/checkpoints/resume_interrupted/epoch_3.pt`. It restores model, optimizer, scheduler, all RNGs and the DataLoader generator, then continues with epochs 4–6.

| Epoch | Segment | Train loss: reference | Train loss: A / B | Val acc: reference | Val acc: A / B | lr: reference | lr: A / B |
|---|---|---|---|---|---|---|---|
| 1 | before crash | 0.476394 | 0.476394 | 86.16% | 86.16% | 1.000e-3 | 1.000e-3 |
| 2 | before crash | 0.315249 | 0.315249 | 88.38% | 88.38% | 9.33e-4 | 9.33e-4 |
| 3 | before crash | 0.262931 | 0.262931 | 89.68% | 89.68% | 7.50e-4 | 7.50e-4 |
| 4 | **after resume** | 0.229387 | 0.229387 | 90.28% | 90.28% | 5.00e-4 | 5.00e-4 |
| 5 | after resume | 0.204117 | 0.204117 | 90.50% | 90.50% | 2.50e-4 | 2.50e-4 |
| 6 | after resume | 0.185923 | 0.185923 | 91.16% | 91.16% | 6.7e-5 | 6.7e-5 |

Test accuracy: **90.91% for both.**

![resume](../results/figures/task7_resume.png)

**The curves continue smoothly — in fact exactly.** The resumed run matches the uninterrupted run **bit for bit** (|Δ| = 0.0 for every metric).

**What makes this work:**
- Saving more than the model weights.
- **The optimizer state** (Adam's moment estimates): without it, Adam restarts with zero momentum and the loss jumps.
- **The scheduler state:** without it, cosine restarts at lr 1e-3.
- **The DataLoader generator and RNG states:** without them, epoch 4 would see a different shuffle.

## Task 8 — Individual project proposal

See [`proposal.md`](proposal.md) (one page):
- **Student:** Abdulla Kaldybek, ID 73687.
- **Problem:** on-device clothing-category classifier for a second-hand marketplace app.
- **Data:** Fashion-MNIST.
- **Success metrics:** ≥ 90% test accuracy, macro-F1 ≥ 0.89, shift robustness.
- **Constraints:** latency ≤ 50 ms and size ≤ 5 MB.
- **Planned optimization:** **knowledge distillation** from a larger teacher CNN into a compact student, then **INT8 post-training quantization** (pruning optional).

## Summary
- A single YAML config, seeded data order and full-state checkpoints make every run reproducible and resumable **bit for bit**.
- With MLflow, all 22 runs (params, per-epoch metrics, artifacts) can be compared in one UI.
- **On a 2-vCPU machine the bottleneck is compute, not data:**
  - extra DataLoader workers slow training down by 16–24%;
  - throughput saturates at batch ~128.
- Larger batches buy throughput but lose accuracy under a fixed epoch and lr budget.
- SGD + momentum with a decaying lr gives the best final accuracy (92.2%); Adam + cosine is the best low-tuning default.
