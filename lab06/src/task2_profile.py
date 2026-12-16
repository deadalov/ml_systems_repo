"""Task 2: profile ONE training epoch with torch.profiler.
Each phase of a training step is wrapped in torch.profiler.record_function:
  data_loading (next(iter) incl. PIL->tensor transforms), forward (incl. loss), backward,
  optimizer_step (incl. zero_grad).
Shares are computed from the profiler's CPU time of these labels. To keep memory bounded the
profiler runs with a schedule of 50-step cycles covering the WHOLE epoch; after each cycle the
label totals and op totals are accumulated and the raw events are dropped. A plain wall-clock
timer per phase is recorded as a cross-check (profiling adds some overhead).
Output: results/task2_profile_breakdown.csv, results/task2_profiler_top_ops.txt, figure."""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LAB_DIR, FashionCNN, build_data, build_optimizer, load_config, set_seed

RES = LAB_DIR / "results"
PHASES = ["data_loading", "forward", "backward", "optimizer_step"]


def main():
    cfg = load_config(LAB_DIR / "configs" / "base.yaml")
    set_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader, _, _ = build_data(cfg, gen)
    model = FashionCNN()
    opt = build_optimizer(cfg, model)
    loss_fn = nn.CrossEntropyLoss()
    wall = {p: 0.0 for p in PHASES}

    prof_ms = {p: 0.0 for p in PHASES}
    op_self_ms, op_calls = {}, {}

    def on_cycle(prof):
        for e in prof.key_averages():
            if e.key in PHASES:
                prof_ms[e.key] += e.cpu_time_total / 1000
            else:
                op_self_ms[e.key] = op_self_ms.get(e.key, 0.0) + e.self_cpu_time_total / 1000
                op_calls[e.key] = op_calls.get(e.key, 0) + e.count

    model.train()
    t_epoch = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU], record_shapes=False,
                 schedule=schedule(wait=0, warmup=0, active=50, repeat=0),
                 on_trace_ready=on_cycle) as prof:
        it = iter(train_loader)
        while True:
            t0 = time.perf_counter()
            with record_function("data_loading"):
                try:
                    x, y = next(it)
                except StopIteration:
                    break
            t1 = time.perf_counter()
            with record_function("forward"):
                loss = loss_fn(model(x), y)
            t2 = time.perf_counter()
            with record_function("backward"):
                loss.backward()
            t3 = time.perf_counter()
            with record_function("optimizer_step"):
                opt.step()
                opt.zero_grad()
            t4 = time.perf_counter()
            for p, dt in zip(PHASES, [t1 - t0, t2 - t1, t3 - t2, t4 - t3]):
                wall[p] += dt
            prof.step()
    epoch_s = time.perf_counter() - t_epoch
    tot_prof = sum(prof_ms.values())
    tot_wall = sum(wall.values())
    rows = [{"phase": p, "profiler_ms": prof_ms.get(p, 0.0),
             "profiler_share_pct": prof_ms.get(p, 0.0) / tot_prof * 100,
             "wallclock_ms": wall[p] * 1000, "wallclock_share_pct": wall[p] / tot_wall * 100}
            for p in PHASES]
    df = pd.DataFrame(rows)
    df.round(2).to_csv(RES / "task2_profile_breakdown.csv", index=False)
    ops = pd.DataFrame({"op": list(op_self_ms), "self_cpu_ms": list(op_self_ms.values()),
                        "calls": [op_calls[k] for k in op_self_ms]}).sort_values("self_cpu_ms", ascending=False)
    ops["self_cpu_share_pct"] = ops.self_cpu_ms / ops.self_cpu_ms.sum() * 100
    ops.head(25).round(2).to_csv(RES / "task2_profiler_top_ops.csv", index=False)
    summary = {"epoch_time_s_with_profiler": epoch_s, "steps": len(train_loader),
               "batch_size": cfg["data"]["batch_size"], "num_workers": cfg["data"]["num_workers"]}
    (RES / "task2_summary.json").write_text(json.dumps(summary, indent=2))
    print(df.round(2).to_string(index=False))
    print(summary)
    print(ops.head(12).round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = ["#c0392b", "#2a6fbb", "#7d3c98", "#1e8449"]
    left = 0
    for (_, r), c in zip(df.iterrows(), colors):
        ax.barh(0, r.profiler_share_pct, left=left, color=c, label=f"{r.phase} {r.profiler_share_pct:.1f}%")
        left += r.profiler_share_pct
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("share of training-step time, % (torch.profiler)")
    ax.set_title(f"Task 2 - One epoch of FashionCNN (batch {cfg['data']['batch_size']}, num_workers=0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "task2_profile_breakdown.png", dpi=150)


if __name__ == "__main__":
    main()
