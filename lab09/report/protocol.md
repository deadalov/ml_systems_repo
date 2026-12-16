# Task 1 — Benchmark Protocol (written before measuring)

Follows the benchmark-component checklist of Reddi Ch. 12.4: problem definition, dataset, model, system under test, metrics, run rules, and reporting.

## 1. Objective
Measure how fast a small CNN classifies **one Fashion-MNIST image at a time** on a CPU. Then explain what limits the speed: batch size, thread count, compute vs. memory, and the runtime (PyTorch vs. ONNX Runtime).

## 2. Workload
| Item | Value |
|---|---|
| Model | `FashionCNN` from lab03 (Conv 16 → Conv 32 → FC 128 → FC 10), FP32, `eval()` mode |
| Training (not timed) | 12,000-image Fashion-MNIST subset, 3 epochs, Adam lr 1e-3, batch 64, seed 42 |
| Input | one fixed test image, chosen with `RandomState(42)`, shape `[1, 1, 28, 28]`, lab03 normalisation |
| Task | single-sample inference (batch size 1) under `torch.inference_mode()` |
| Quality check | test accuracy is reported (86.2%), so a fast but broken model cannot pass unnoticed |

## 3. Metrics
- **Latency**: wall-clock time of one `model(x)` call (`time.perf_counter_ns`). Report **p50, p95, p99**, mean, std, min and max, never only the mean of a single run.
- **Throughput**: images/s = batch size / p50 latency.
- **Cold start**: latency of the first call in a fresh process, compared with the steady-state p50.
- **Run-to-run variation**: spread of the per-run p50 over independent processes (min–max and coefficient of variation).
- **Roofline**: achieved GFLOP/s (matmul) and GB/s (element-wise add), compared with the published peak.
- **Energy / carbon**: Wh and g CO₂-eq estimated by CodeCarbon.

## 4. Run rules
| Rule | Value |
|---|---|
| Warm-up | **10** calls, timed but discarded (kept only for the cold-start analysis) |
| Repetitions | **100** timed calls per run |
| Seed | **42** (`random`, `numpy`, `torch`) |
| Independent runs | **5 fresh processes** for latency (Task 2) and for each runtime (Task 7); runtimes are alternated. Sweeps (Tasks 3, 4) are repeated **3 rounds** and the median is reported |
| Threads | `torch.set_num_threads(max)` = all logical CPUs, and the same `intra_op_num_threads` for ONNX Runtime. Only Task 4 changes it |
| Timer | `time.perf_counter_ns`, one measurement per call (not one timer around a loop) |
| Gradients | disabled (`inference_mode`) |
| Large roofline kernels | matmul n = 1024 / 2048 use 30 / 10 repetitions, and add with arrays ≥ 64 MB uses 20, so the run stays short. The median is used |

## 5. Controlled conditions (checklist before every measurement)
- [ ] Laptop **plugged in**, performance power mode (no battery saver).
- [ ] **Close other apps**: browser, IDE indexing, sync clients, video calls.
- [ ] No other heavy process running (check `top` / Activity Monitor).
- [ ] Same Python environment (`requirements.txt`). Versions are written to `results/environment.json`.
- [ ] Let the machine idle for about 1 minute before starting, so it is not hot from the previous job.
- [ ] Do not touch the computer while it runs: `python lab09/src/run_all.py` (~2 min).

## 6. System under test (as actually measured)
- **Machine:** this run was executed on a cloud **Linux VM**: Intel Xeon 6 (Granite Rapids) @ 2.3 GHz, 2 vCPU, 8 GB RAM, no GPU.
- **Software:** Python 3.13, PyTorch 2.15 (CPU), ONNX Runtime 1.29, CodeCarbon 3.3. Exact versions are in `results/environment.json`.
- **Deviation from the protocol:** "plug in laptop / close apps" cannot be applied to a VM. Other tenants on the same physical server ("noisy neighbours") and turbo-frequency changes cannot be controlled. This is why every result is repeated and reported with its spread.
- To reproduce on my own laptop, follow section 5 and run the same command. Absolute numbers will differ; the method stays the same.

## 7. Reporting rules
- Always give a distribution (percentiles) and the run-to-run spread, never one number.
- A difference between two configurations is called real **only if it is larger than the run-to-run variation**: the ranges of the per-run p50 do not overlap, and a Mann–Whitney U test gives p < 0.05.
- Every estimate (energy, carbon, published peak) states its source and its limitations.

## 8. Known threats to validity
- **Shared VM:** noisy neighbours, CPU frequency scaling and turbo, and a hypervisor that hides the real cores.
- **Single-sample latency is ~0.1–0.2 ms**, so Python and framework overhead are a large part of it.
- **Small test set for accuracy:** accuracy is only a sanity check, not a result.
- **No hardware power meter** is available (no RAPL access), so energy is modelled, not measured.
