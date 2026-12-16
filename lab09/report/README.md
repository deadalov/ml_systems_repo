# Lab 9: Benchmarking and Acceleration Concepts

**Reading:** Reddi — Ch. 11 AI Acceleration (§11.3 compute primitives, §11.4 memory systems); Ch. 12 Benchmarking AI (§§12.4–12.9); Ch. 18 Sustainable AI (§18.3, §18.3.4 training vs inference).

## How to run

From the repository root, after going through the checklist in [`protocol.md`](protocol.md):

```bash
pip install -r requirements.txt
python lab09/src/run_all.py        # all measurements, ~2 min on CPU
```

| File | Content |
|---|---|
| `report/protocol.md` | **Task 1** — benchmark protocol (written before measuring) |
| `src/common.py` | model (lab03 `FashionCNN`), data, timer, protocol constants |
| `src/latency_worker.py` | one benchmark run in a fresh process (PyTorch or ONNX) |
| `src/task2_latency.py` … `src/task7_pytorch_vs_onnx.py` | Tasks 2–7 |
| `results/` | CSV/JSON results, `environment.json`, `run_log.txt`; figures are in `results/figures/` |

**System under test:**
- Cloud Linux VM: Intel Xeon 6 (Granite Rapids) @ 2.3 GHz, **2 vCPU**, 8 GB RAM, no GPU.
- Software: PyTorch 2.15 (CPU) and ONNX Runtime 1.29.
- The model reaches 86.2% test accuracy (sanity check).
- Because it is a shared VM, "plug in / close apps" could not be enforced. Every result is therefore repeated, and its spread is reported (see `protocol.md` §6).

---

## Task 1 — Protocol
See [`protocol.md`](protocol.md). It covers:
- **workload:** single-sample FashionCNN inference;
- **metrics:** p50/p95/p99 latency and throughput;
- **run rules:** warm-up 10, 100 repetitions, seed 42, 5 fresh processes, fixed threads;
- the controlled-conditions checklist, the system description, the rule for calling a difference "real", and the threats to validity.

## Task 2 — Single-sample latency

5 fresh processes × (10 warm-up + 100 timed calls), PyTorch, 2 threads.

| | p50 | p95 | p99 | mean | max |
|---|---|---|---|---|---|
| **All 500 calls** | **0.154 ms** | **0.247 ms** | **0.348 ms** | 0.170 ms | 2.52 ms |

| Run | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| p50, ms | 0.177 | 0.123 | 0.121 | 0.165 | 0.190 |
| first call (cold), ms | 1.64 | 1.42 | 1.31 | 1.66 | 1.79 |

- Run-to-run p50 ranges from 0.121 to 0.190 ms (**CV 20%**). Even with a fixed protocol, one run is not enough on a shared VM.
- Single-sample throughput is 1 / p50 ≈ **6,500 images/s**.

![histogram](../results/figures/task2_latency_histogram.png)
![cold start](../results/figures/task2_cold_start.png)

**Cold-start effects:**
- **First call: 1.3–1.8 ms, about 10× the steady-state p50.** On the first call PyTorch picks convolution kernels, allocates memory buffers, and fills instruction and data caches.
- **Calls 2–4 are still 0.17–0.32 ms.** Latency settles after about 3–5 calls. The 10 warm-up calls are enough, which is why they are discarded.
- **Process start-up before the first call is ~2.3–2.7 s** (Python imports, loading data and weights). For a serverless or "scale-to-zero" deployment this cost, not the 0.15 ms, dominates the user-visible latency.
- **The distribution has a long right tail.** p99 is 2.3× p50 and the maximum is 2.5 ms. These outliers come from OS scheduling and other VM tenants, which is why p95/p99 must be reported and not only the mean.

## Task 3 — Throughput vs batch size

3 interleaved rounds; values are medians (shaded band in the plot = min–max over rounds).

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| p50 latency, ms | 0.14 | 0.32 | 0.43 | 0.80 | 1.28 | 2.47 | 4.67 | 9.09 |
| **Throughput, img/s** | 7,071 | 6,239 | 9,209 | 10,030 | 12,494 | **12,952** | 13,708 | 14,082 |
| Latency per image, ms | 0.141 | 0.160 | 0.109 | 0.100 | 0.080 | 0.077 | 0.073 | 0.071 |

![throughput](../results/figures/task3_throughput_vs_batch.png)

**Where throughput stops improving: around batch 32.**
- Batch 32 is the smallest batch that reaches ≥ 90% of the best throughput.
- From 1 to 16, throughput rises by 77%. From 16 to 128 it rises by only 13%, and the gains after 32 (+6%, +3%) are smaller than the round-to-round spread.
- **Why it rises:**
  - The fixed cost per call (Python, operator dispatch, reading the 0.83 MB of weights) is shared by more images.
  - The arithmetic intensity grows with the batch: weights are read once and used B times.
- **Why it saturates:** once the batch is large, the 2 cores are busy computing, so a bigger batch only makes each call longer.
- **Batch 2 is slower than batch 1.** PyTorch uses different kernels for very small batches. This is an example of why the whole curve has to be measured.
- **Trade-off:** batch 128 makes each request wait about 9 ms instead of 0.14 ms. For an interactive service, a batch of about 16–32 is a better compromise.

## Task 4 — Thread scaling

Batch 64 (a single image is too small to split across threads), 3 interleaved rounds, median.

| Threads | 1 | **2 (max)** | 4 | 8 |
|---|---|---|---|---|
| p50, ms | 7.83 | **4.69** | 6.12 | 15.79 |
| Speedup | 1.00× | **1.67×** | 1.28× | 0.50× |
| Ideal | 1 | 2 | 4 | 8 |
| Efficiency | 100% | 84% | — | — |

![threads](../results/figures/task4_thread_speedup.png)

- **The VM has only 2 logical CPUs, so "max" = 2.**
  - 2 threads give **1.67×**, not 2×. Part of the work is serial (Python, the small FC layers, synchronisation between threads), as Amdahl's law predicts.
  - 4 and 8 threads **oversubscribe** the 2 cores. Threads wait for each other and the OS switches between them, so 8 threads are **2× slower than one thread**.
- **Lesson:** never set more compute threads than physical cores. On a laptop with more cores, the curve should keep rising up to the core count and then flatten.

## Task 5 — Roofline experiment

**Published peak** for this CPU:
- **Compute:** Intel ARK lists **2 AVX-512 FMA units per core** for Xeon 6 P-cores. FP32 peak = 2 units × 16 lanes × 2 FLOP × 2.3 GHz = 147 GFLOP/s per core, so **294 GFLOP/s for 2 vCPUs**.
- **Memory:** 12 × DDR5-6400 channels = **614 GB/s per socket**. That bandwidth belongs to the whole CPU with up to 128 cores. A 2-vCPU VM gets only a small share, so the roofline uses the **measured** DRAM bandwidth.

| Kernel | Size | Arithmetic intensity, FLOP/B | Achieved | % of peak FLOP/s | Class |
|---|---|---|---|---|---|
| matmul | 128 | 21 | 174 GFLOP/s | 59% | compute-bound |
| matmul | 256 | 43 | 211 GFLOP/s | 72% | compute-bound |
| matmul | 512 | 85 | 215 GFLOP/s | 73% | compute-bound |
| matmul | 1024 | 171 | 217 GFLOP/s | 74% | compute-bound |
| matmul | 2048 | 341 | **227 GFLOP/s** | **77%** | compute-bound |
| add | 64 KB–1 MB per array | 0.083 | 84–157 GB/s (cache) | 2–4% | memory-bound |
| add | 4–16 MB per array | 0.083 | 38–45 GB/s (L3) | ~1% | memory-bound |
| add | 64–256 MB per array | 0.083 | **19–21 GB/s (DRAM)** | 0.5% | memory-bound |

- Matmul FLOP/s = 2n³/time. Add bandwidth = 3·4·N/time, and add does 1 FLOP per element.
- Ridge point = 294 GFLOP/s ÷ 20.9 GB/s = **14.1 FLOP/byte**.

![roofline](../results/figures/task5_roofline.png)
![bandwidth](../results/figures/task5_add_bandwidth.png)

**Classification:**
- **Matmul is compute-bound.**
  - Its intensity (n/6 = 21–341 FLOP/B) is far right of the ridge point.
  - It reaches 59–77% of peak, and the larger the matrix, the closer it gets (better cache blocking, less loop overhead).
  - Speed is limited by the FMA units, not by memory.
- **Element-wise add is memory-bound.**
  - Its intensity is only 1/12 FLOP/B, and it uses < 5% of peak compute.
  - Its speed follows the memory hierarchy: ~157 GB/s while the arrays fit in L2/L3, dropping to ~20 GB/s once they spill to DRAM.
  - A faster ALU would not help; only more bandwidth would.
- **FashionCNN in this picture:**
  - About **2.4 MFLOP per image** and 0.83 MB of weights, so at batch 1 the intensity is only ~3 FLOP/B, left of the ridge point. Single-sample inference is memory- and overhead-bound: it reaches only ~16 GFLOP/s (5% of peak).
  - With batching the weights are reused, the intensity grows, and the model moves right on the roofline. This is exactly the throughput gain seen in Task 3 (14,000 img/s × 2.4 MFLOP ≈ 34 GFLOP/s at batch 128).
- **Note on variability:**
  - In a preliminary run, matmul n = 256 reached 323 GFLOP/s, above the 2.3 GHz "peak". The CPU was running at turbo frequency.
  - The published peak at base clock is therefore not a hard ceiling. On a shared VM, both turbo and noisy neighbours move the measured numbers by ±30%.

## Task 6 — Energy and carbon (CodeCarbon)

CodeCarbon 3.3, offline mode, country = Poland.

| Run | Time | Energy | CO₂-eq | Energy per image |
|---|---|---|---|---|
| **Training** (3 epochs × 12,000 images) | 5.8 s | **0.0290 Wh** | **0.0171 g** | 2.9 mJ |
| **Inference**, 10,000 test images, batch 64 | 0.70 s | **0.0035 Wh** | **0.0021 g** | 1.26 mJ |
| Inference, 10,000 images, batch 1 | 1.71 s | 0.0086 Wh | 0.0050 g | 3.1 mJ |

![energy](../results/figures/task6_energy_carbon.png)

**Results:**
- One training run uses about **8.3×** the energy of one inference pass over the test set. So after roughly 83,000 predictions, the deployed model has used more energy than its training. This matches Reddi §18.3.4: for a model in production, **inference usually dominates the lifetime footprint**, even though training is the bigger single event.
- Batch-1 inference needs **2.4× more energy per image** than batch 64. Faster per image means less energy per image, so the efficiency gains from Task 3 are also carbon savings.

**Why these are only estimates:**
1. **No power meter.** The VM has no RAPL counters. CodeCarbon does not know this CPU model, so it assumes a default **4 W per thread** (8 W) × measured CPU load. The real Xeon power is different and is shared with other tenants.
2. **RAM power is a fixed model (10 W)**, not a measurement. It makes up more than half of the estimated energy.
3. **Missing parts:** cooling and data-centre overhead (PUE), network, storage, and the embodied carbon of manufacturing the hardware.
4. **Carbon intensity** is a yearly country average for Poland (588.6 g CO₂/kWh from CodeCarbon's data). The real grid mix changes by hour, and the cloud data centre may not be in Poland at all.
5. **Very short runs (0.7–6 s)** with 1-second sampling, so the start and stop of each run add relative error.
6. One training run excludes hyper-parameter search and repeated experiments, which in practice multiply the training cost.

## Task 7 — PyTorch vs ONNX Runtime

Same protocol for both runtimes:
- same image, warm-up 10 and 100 reps, 2 threads;
- 5 fresh processes per runtime, alternated (torch, onnx, torch, …);
- model exported with `torch.onnx.export`. Outputs match to within **4.8 × 10⁻⁶** on 256 images.

| | Per-run p50 (5 runs) | Median p50 | Run-to-run CV | Cold first call |
|---|---|---|---|---|
| PyTorch | 0.161 – 0.193 ms | **0.179 ms** | 7.5% | 1.6–3.1 ms |
| ONNX Runtime | 0.035 – 0.053 ms | **0.044 ms** | 16.4% | 0.44–0.59 ms |

![onnx](../results/figures/task7_pytorch_vs_onnx.png)

**Verdict: the difference exceeds run-to-run variation.**
- ONNX Runtime is **≈ 4.1× faster** for single-sample inference.
- The ranges of the 5 per-run p50 values do not overlap: the slowest ONNX run (0.053 ms) is still 3× faster than the fastest PyTorch run (0.161 ms).
- The Mann–Whitney U test gives p = 0.008, the smallest value possible with 5 vs 5 runs.

**Why ONNX Runtime is faster:**
- At batch 1, most of PyTorch's 0.18 ms is framework overhead: Python, eager dispatch of every operator, and autograd bookkeeping.
- ONNX Runtime runs a pre-optimised static graph in C++, with fused Conv+ReLU and no Python per operator.
- **Caveat:** for large batches, where the time is dominated by the convolution kernels themselves, the gap is expected to be much smaller. PyTorch's 0.179 ms here is also higher than the 0.154 ms in Task 2, which is another reminder of session-to-session variation.

## Conclusions
- A single timing is meaningless on a shared machine. Percentiles, repeated fresh-process runs and a written protocol are what make the numbers trustworthy (run-to-run CV was 7–20%).
- Small-batch CNN inference on a CPU is overhead- and memory-bound. Batching (up to ~32), the right number of threads (= cores) and a leaner runtime (ONNX, 4×) matter more than peak FLOP/s.
- The roofline correctly separates compute-bound matmul (up to 77% of peak) from memory-bound element-wise add (≈ 20 GB/s from DRAM).
- Energy numbers from CodeCarbon on a VM are rough estimates. Still, they show that inference at scale outweighs one training run.

**Sources for peak numbers:**
- [Intel ARK — Xeon 6 P-core (2 AVX-512 FMA units per core)](https://ark.intel.com/content/www/us/en/ark/products/240785/intel-xeon-6972p-processor-480m-cache-2-40-ghz.html)
- [The Register — Granite Rapids, 12 DDR5-6400 channels, 614 GB/s](https://www.theregister.com/2024/09/24/intel_xeon_6p/)
- [Red Hat — Xeon 6 is CPU family 6, model 173](https://www.redhat.com/en/blog/red-hat-enterprise-linux-performance-results-intelr-xeonr-6-processors)
