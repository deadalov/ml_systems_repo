"""Task 5 [25]: roofline-style experiment.
- matmul n x n (float32), n in [128, 256, 512, 1024, 2048]: FLOP/s = 2 n^3 / time
- element-wise add c = a + b (float32), N elements: bandwidth = 3 * 4 * N / time
  (read a, read b, write c; 4 bytes each)
- compare with published peaks and classify compute- vs memory-bound.
Protocol: warm-up 10 + 100 reps for small sizes; for the largest sizes fewer reps
(see REPS_FOR) so the whole experiment stays in a few minutes. Median time is used.
Output: results/task5_*.csv/json + figure."""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import RESULTS_DIR, FIG_DIR, MAX_THREADS, time_calls, set_seed, save_json

MATMUL_N = [128, 256, 512, 1024, 2048]
ADD_N = [2**14, 2**16, 2**18, 2**20, 2**22, 2**24, 2**26]   # 64 KB ... 256 MB per array

# ---- published peak for the CPU of this machine --------------------------------
# Intel Xeon 6 (Granite Rapids, CPU family 6 model 173), 2.3 GHz, 2 vCPUs.
# Intel ARK: 2 AVX-512 FMA units per core.
# FP32 peak per core = 2 FMA units x 16 FP32 lanes x 2 FLOP (mul+add) x 2.3 GHz = 147.2 GFLOP/s
# Memory: 12 channels DDR5-6400 = 614 GB/s per socket (shared by the whole socket;
# a 2-vCPU VM gets only a small share). See report/README.md for sources.
PEAK = {
    "cpu": "Intel Xeon 6 (Granite Rapids) @ 2.3 GHz, 2 vCPU",
    "fma_units_per_core": 2, "fp32_lanes": 16, "ghz": 2.3, "cores": MAX_THREADS,
    "peak_gflops_fp32": 2 * 16 * 2 * 2.3 * MAX_THREADS,
    "peak_bandwidth_socket_gbs": 614.4,
}


def reps_for_matmul(n):
    return {1024: 30, 2048: 10}.get(n, 100)


def reps_for_add(n):
    return 20 if n >= 2**24 else 100


def main():
    set_seed()
    torch.set_num_threads(MAX_THREADS)
    rows = []
    for n in MATMUL_N:
        a, b = torch.randn(n, n), torch.randn(n, n)
        c = torch.empty(n, n)
        _, meas = time_calls(lambda: torch.mm(a, b, out=c), warmup=10, reps=reps_for_matmul(n))
        t = np.median(meas) / 1000
        flops = 2 * n**3
        bytes_min = 3 * 4 * n * n                     # read A, B, write C once
        rows.append({"kernel": "matmul", "size": n, "reps": len(meas), "median_ms": t * 1000,
                     "gflops": flops / t / 1e9, "gbs": bytes_min / t / 1e9,
                     "arith_intensity_flop_per_byte": flops / bytes_min})
    for n in ADD_N:
        a, b = torch.randn(n), torch.randn(n)
        c = torch.empty(n)
        _, meas = time_calls(lambda: torch.add(a, b, out=c), warmup=10, reps=reps_for_add(n))
        t = np.median(meas) / 1000
        rows.append({"kernel": "add", "size": n, "reps": len(meas), "median_ms": t * 1000,
                     "gflops": n / t / 1e9, "gbs": 3 * 4 * n / t / 1e9,
                     "arith_intensity_flop_per_byte": n / (3 * 4 * n)})
    df = pd.DataFrame(rows)

    # measured "DRAM" bandwidth = add on the largest arrays (do not fit in cache)
    bw_dram = df[(df.kernel == "add") & (df["size"] >= 2**24)].gbs.max()
    peak_f = PEAK["peak_gflops_fp32"]
    ridge_measured = peak_f / bw_dram
    ridge_published = peak_f / PEAK["peak_bandwidth_socket_gbs"]
    df["pct_of_peak_flops"] = df.gflops / peak_f * 100

    def classify(r):
        bound = "compute-bound" if r.arith_intensity_flop_per_byte > ridge_measured else "memory-bound"
        return bound
    df["class_by_roofline"] = df.apply(classify, axis=1)
    df.round(4).to_csv(RESULTS_DIR / "task5_roofline.csv", index=False)
    summary = {**PEAK, "measured_dram_bandwidth_gbs": float(bw_dram),
               "best_matmul_gflops": float(df[df.kernel == "matmul"].gflops.max()),
               "ridge_point_measured_bw_flop_per_byte": float(ridge_measured),
               "ridge_point_published_bw_flop_per_byte": float(ridge_published)}
    save_json(summary, "task5_roofline_summary.json")
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))

    # ---- roofline plot ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ai = np.logspace(-2, 3, 200)
    ax.plot(ai, np.minimum(peak_f, ai * bw_dram), color="black", lw=1.8,
            label=f"roofline: peak {peak_f:.0f} GFLOP/s, measured BW {bw_dram:.1f} GB/s")
    ax.plot(ai, np.minimum(peak_f, ai * PEAK["peak_bandwidth_socket_gbs"]), color="gray",
            lw=1, ls=":", label="published socket BW 614 GB/s (whole CPU, not this VM)")
    m = df[df.kernel == "matmul"]
    ax.scatter(m.arith_intensity_flop_per_byte, m.gflops, color="#2a6fbb", zorder=3,
               label="matmul n=128..2048")
    for _, r in m.iterrows():
        ax.annotate(f"n={r['size']}", (r.arith_intensity_flop_per_byte, r.gflops),
                    textcoords="offset points", xytext=(5, -10), fontsize=7)
    a = df[df.kernel == "add"]
    ax.scatter(a.arith_intensity_flop_per_byte * np.linspace(0.85, 1.15, len(a)), a.gflops,
               color="#c0392b", zorder=3, label="element-wise add (64 KB..256 MB arrays)")
    ax.axvline(ridge_measured, color="#7d3c98", ls="--", lw=1,
               label=f"ridge point {ridge_measured:.1f} FLOP/byte")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity, FLOP / byte")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title("Task 5 - Roofline (FP32, this machine)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task5_roofline.png", dpi=150)

    # bandwidth vs array size (shows cache levels)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(a["size"] * 4 / 1024**2, a.gbs, marker="o", color="#c0392b")
    ax.set_xscale("log")
    ax.set_xlabel("size of ONE array, MB (3 arrays touched)")
    ax.set_ylabel("achieved bandwidth, GB/s")
    ax.set_title("Task 5 - Element-wise add bandwidth vs array size")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task5_add_bandwidth.png", dpi=150)


if __name__ == "__main__":
    main()
