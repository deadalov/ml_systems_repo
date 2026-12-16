"""Task 4: run Locust at concurrency [1, 10, 50, 100] against a local uvicorn server
(1 worker process) and record p50/p95/p99. Compare with Lab 9 offline latency.
Run from the repository root: python lab10/scripts/load_test.py   (~3 min)"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = Path(__file__).resolve().parents[1]
RES = LAB / "results"
USERS = [1, 10, 50, 100]
DURATION = "30s"
PORT = 8000
LAB9_OFFLINE = LAB.parent / "lab09" / "results" / "task2_latency_summary.json"


def wait_ready(url, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("server did not start")


def main():
    RES.mkdir(exist_ok=True)
    log_dir = tempfile.mkdtemp(prefix="lab10_load_logs_")
    env = {**os.environ, "LOG_DIR": log_dir}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host",
                               "127.0.0.1", "--port", str(PORT), "--workers", "1",
                               "--log-level", "warning"], cwd=LAB, env=env)
    rows = []
    try:
        wait_ready(f"http://127.0.0.1:{PORT}/health")
        # warm-up: 50 requests (not measured)
        img = (np.load(LAB / "tests/fixtures/test_1000.npz")["images"][0] / 255.0).tolist()
        body = json.dumps({"pixels": img}).encode()
        for _ in range(50):
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/predict", data=body,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req).read()
        for u in USERS:
            lat_file = RES / f"locust_latencies_u{u}.npy"
            cmd = ["locust", "-f", str(LAB / "locustfile.py"), "--headless", "-u", str(u),
                   "-r", str(u), "-t", DURATION, "--host", f"http://127.0.0.1:{PORT}",
                   "--csv", str(RES / f"locust_u{u}"), "--only-summary", "--loglevel", "WARNING"]
            print(">>", " ".join(cmd[3:]), flush=True)
            subprocess.run(cmd, cwd=LAB, env={**os.environ, "LOCUST_LAT_OUT": str(lat_file)},
                           check=False, capture_output=True)
            lat = np.load(lat_file)
            stats = pd.read_csv(RES / f"locust_u{u}_stats.csv")
            agg = stats[stats.Name == "Aggregated"].iloc[0]
            rows.append({"users": u, "requests": int(agg["Request Count"]),
                         "failures": int(agg["Failure Count"]),
                         "rps": float(agg["Requests/s"]),
                         "p50_ms": float(np.percentile(lat, 50)),
                         "p95_ms": float(np.percentile(lat, 95)),
                         "p99_ms": float(np.percentile(lat, 99)),
                         "mean_ms": float(lat.mean()),
                         "locust_p50_ms_rounded": float(agg["50%"]),
                         "locust_p95_ms_rounded": float(agg["95%"]),
                         "locust_p99_ms_rounded": float(agg["99%"])})
            lat_file.unlink()
            for f in RES.glob(f"locust_u{u}_*.csv"):
                if not f.name.endswith("_stats.csv"):
                    f.unlink()
            print(rows[-1], flush=True)
    finally:
        server.terminate()
        server.wait()

    df = pd.DataFrame(rows)
    # server-side time (validation + preprocessing + model) from the request log.
    # Requests are logged in order: 50 warm-up, then each concurrency level in turn.
    srv = pd.read_json(Path(log_dir) / "requests.jsonl", lines=True).iloc[50:]
    start = 0
    srv_p50, srv_p99 = [], []
    for n in df.requests:
        chunk = srv.latency_ms.iloc[start:start + n]
        srv_p50.append(float(chunk.quantile(.5)))
        srv_p99.append(float(chunk.quantile(.99)))
        start += n
    df["server_side_p50_ms"] = srv_p50
    df["server_side_p99_ms"] = srv_p99
    df["queue_and_http_p50_ms"] = df.p50_ms - df.server_side_p50_ms
    server_side = {"p50_ms": float(srv.latency_ms.quantile(.5)),
                   "p95_ms": float(srv.latency_ms.quantile(.95)),
                   "p99_ms": float(srv.latency_ms.quantile(.99)), "n": int(len(srv))}
    off = json.loads(LAB9_OFFLINE.read_text())["pooled_500"] if LAB9_OFFLINE.exists() else None
    df["p50_vs_lab9_offline_x"] = df.p50_ms / off["p50"] if off else None
    df.round(3).to_csv(RES / "load_test.csv", index=False)
    json.dump({"server_side_latency": server_side, "lab9_offline": off},
              open(RES / "load_test_summary.json", "w"), indent=2)
    print(df.round(3).to_string(index=False))
    print("server-side:", server_side, "\nlab9 offline:", off)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, c in [("p50_ms", "#1e8449"), ("p95_ms", "#d68910"), ("p99_ms", "#c0392b")]:
        axes[0].plot(df.users, df[k], marker="o", color=c, label=k.replace("_ms", ""))
    if off:
        axes[0].axhline(off["p50"], color="gray", ls="--", label=f"Lab 9 offline p50 ({off['p50']:.2f} ms)")
    axes[0].plot(df.users, df.server_side_p50_ms, marker="s", color="purple", ls=":",
                 label="server-side p50 (validation + model)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks(USERS, [str(u) for u in USERS])
    axes[0].set_xlabel("concurrent users")
    axes[0].set_ylabel("end-to-end latency, ms (log)")
    axes[0].set_title("Latency vs concurrency")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, which="both")
    axes[1].plot(df.users, df.rps, marker="o", color="#2a6fbb")
    axes[1].set_xscale("log")
    axes[1].set_xticks(USERS, [str(u) for u in USERS])
    axes[1].set_xlabel("concurrent users")
    axes[1].set_ylabel("requests / second")
    axes[1].set_ylim(0, df.rps.max() * 1.15)
    axes[1].set_title("Throughput vs concurrency")
    axes[1].grid(alpha=0.3)
    fig.suptitle("Task 4 - Locust load test of POST /predict (1 uvicorn worker, 2 vCPU)")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "load_test.png", dpi=150)


if __name__ == "__main__":
    main()
