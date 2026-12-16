"""Task 4 (memory part): clean peak-memory measurement per batch size.
In the full 5-epoch runs the peak RSS is set by the validation pass (fixed batch 1000), which
hides the training batch size. Here every batch size gets a FRESH process that builds model
and data, records RSS, then runs 30 training steps (no evaluation) and records the peak again.
Also reports the analytic size of the forward activations per batch.
Merges the result into results/task4_batch_size.csv and redraws the figure."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pipeline import LAB_DIR

BATCHES = [32, 64, 128, 256, 512]
RES = LAB_DIR / "results"

CHILD = r'''
import json, sys, resource, torch, torch.nn as nn
sys.path.insert(0, sys.argv[2])
from pipeline import FashionCNN, build_data, build_optimizer, load_config, set_seed, LAB_DIR
b = int(sys.argv[1])
cfg = load_config(LAB_DIR / "configs" / "base.yaml", [f"data.batch_size={b}"])
set_seed(42)
torch.set_num_threads(2)
loader, _, _ = build_data(cfg, torch.Generator().manual_seed(42))
model = FashionCNN(); opt = build_optimizer(cfg, model); loss_fn = nn.CrossEntropyLoss()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
before = rss()
for i, (x, y) in enumerate(loader):
    if i == 30: break
    loss = loss_fn(model(x), y); loss.backward(); opt.step(); opt.zero_grad()
print(json.dumps({"rss_before_mb": before, "rss_peak_mb": rss()}))
'''


def activations_mb(b):
    # forward tensors kept for backward (float32): conv1 out, relu1, pool1, conv2 out, relu2,
    # pool2/flatten, fc1 out, relu3, logits
    per_img = (16 * 28 * 28) * 2 + 16 * 14 * 14 + (32 * 14 * 14) * 2 + 32 * 7 * 7 + 128 * 2 + 10
    return b * per_img * 4 / 1024**2


def main():
    rows = []
    for b in BATCHES:
        out = subprocess.run([sys.executable, "-c", CHILD, str(b), str(HERE)], capture_output=True,
                             text=True, check=True)
        d = json.loads(out.stdout.strip().splitlines()[-1])
        rows.append({"batch_size": b, "train_only_peak_delta_mb": d["rss_peak_mb"] - d["rss_before_mb"],
                     "train_only_peak_rss_mb": d["rss_peak_mb"],
                     "activations_analytic_mb": activations_mb(b)})
        print(rows[-1], flush=True)
    mem = pd.DataFrame(rows)
    df = pd.read_csv(RES / "task4_batch_size.csv")
    df = df.drop(columns=[c for c in mem.columns if c != "batch_size" and c in df.columns])
    df = df.merge(mem, on="batch_size")
    df.round(4).to_csv(RES / "task4_batch_size.csv", index=False)
    print(df.round(3).to_string(index=False))
    from task4_batch_size import plot
    plot(df)


if __name__ == "__main__":
    main()
