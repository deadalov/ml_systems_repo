"""Task 7 [10]: PyTorch vs ONNX Runtime under the same protocol
(single sample, warm-up 10, 100 reps, seed 42, same thread count, 5 fresh processes each,
run in alternating order).
The difference is called real only if it is larger than the run-to-run variation:
  (a) the ranges of the 5 per-run p50 values do not overlap, and
  (b) a Mann-Whitney U test on the 5 vs 5 run medians gives p < 0.05.
Output: results/task7_*.csv/json + figure."""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.stats import mannwhitneyu

from common import RESULTS_DIR, FIG_DIR, MODEL_DIR, get_model, load_fashion_mnist, percentiles, save_json
from task2_latency import run_workers, RUNS


def export_onnx():
    model = get_model()
    x = torch.randn(1, 1, 28, 28)
    path = MODEL_DIR / "fashion_cnn.onnx"
    try:   # new exporter (torch >= 2.5, needs onnxscript)
        torch.onnx.export(model, (x,), str(path), input_names=["input"],
                          output_names=["logits"], dynamo=True, external_data=False)
    except TypeError:  # older torch (e.g. 2.3 from requirements.txt): classic exporter
        torch.onnx.export(model, (x,), str(path), input_names=["input"],
                          output_names=["logits"], opset_version=17)
    # correctness check: same outputs on 256 test images
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    _, _, Xte, _ = load_fashion_mnist()
    diffs = []
    with torch.inference_mode():
        for i in range(256):
            xi = Xte[i:i + 1]
            ref = model(xi).numpy()
            out = sess.run(None, {"input": xi.numpy()})[0]
            diffs.append(np.abs(ref - out).max())
    return float(np.max(diffs))


def main():
    max_diff = export_onnx()
    print("max |pytorch - onnx| logits on 256 images:", max_diff)

    # interleave the two runtimes (torch, onnx, torch, onnx, ...) so slow drift of the
    # machine affects both equally
    runs = {"PyTorch": [], "ONNX Runtime": []}
    for _ in range(RUNS):
        runs["PyTorch"] += run_workers("torch", runs=1)
        runs["ONNX Runtime"] += run_workers("onnx", runs=1)
    save_json(runs["ONNX Runtime"], "task7_raw_onnx.json")
    rows = []
    for name, rs in runs.items():
        for i, r in enumerate(rs):
            rows.append({"runtime": name, "run": i + 1, "cold_first_call_ms": r["warmup_ms"][0],
                         **percentiles(r["measured_ms"])})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS_DIR / "task7_per_run.csv", index=False)

    pt, ox = df[df.runtime == "PyTorch"], df[df.runtime == "ONNX Runtime"]
    overlap = not (pt.p50.min() > ox.p50.max() or ox.p50.min() > pt.p50.max())
    u, pval = mannwhitneyu(pt.p50, ox.p50, alternative="two-sided")
    pooled = {k: percentiles(np.concatenate([r["measured_ms"] for r in rs])) for k, rs in runs.items()}
    summary = {
        "max_abs_logit_diff": max_diff,
        "pytorch_p50_median_of_runs": float(pt.p50.median()),
        "onnx_p50_median_of_runs": float(ox.p50.median()),
        "speedup_onnx_vs_pytorch": float(pt.p50.median() / ox.p50.median()),
        "pytorch_run_p50_range": [float(pt.p50.min()), float(pt.p50.max())],
        "onnx_run_p50_range": [float(ox.p50.min()), float(ox.p50.max())],
        "pytorch_run_to_run_cv_percent": float(pt.p50.std(ddof=1) / pt.p50.mean() * 100),
        "onnx_run_to_run_cv_percent": float(ox.p50.std(ddof=1) / ox.p50.mean() * 100),
        "ranges_overlap": bool(overlap), "mannwhitney_p": float(pval),
        "difference_exceeds_run_to_run_variation": bool((not overlap) and pval < 0.05),
        "pooled": pooled,
    }
    save_json(summary, "task7_summary.json")
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "pooled"}, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"PyTorch": "#c0392b", "ONNX Runtime": "#2a6fbb"}
    for name, rs in runs.items():
        allm = np.concatenate([r["measured_ms"] for r in rs])
        axes[0].hist(allm, bins=60, alpha=0.6, color=colors[name], label=name)
    axes[0].set_xlabel("single-sample latency, ms")
    axes[0].set_ylabel("count (5 runs x 100)")
    axes[0].set_title("Latency distributions")
    axes[0].legend()
    for j, name in enumerate(["PyTorch", "ONNX Runtime"]):
        d = df[df.runtime == name]
        axes[1].scatter([j] * len(d), d.p50, color=colors[name], s=40, zorder=3)
        axes[1].plot([j - 0.15, j + 0.15], [d.p50.median()] * 2, color="black", lw=2)
    axes[1].set_xticks([0, 1], ["PyTorch", "ONNX Runtime"])
    axes[1].set_ylabel("p50 latency of each run, ms")
    axes[1].set_ylim(0, None)
    verdict = "exceeds" if summary["difference_exceeds_run_to_run_variation"] else "does NOT exceed"
    axes[1].set_title(f"Per-run p50 (5 fresh processes each)\ndifference {verdict} run-to-run variation",
                      fontsize=10)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Task 7 - PyTorch vs ONNX Runtime, same protocol")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task7_pytorch_vs_onnx.png", dpi=150)


if __name__ == "__main__":
    main()
