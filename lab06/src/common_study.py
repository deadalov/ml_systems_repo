"""Helper: run src/train.py in a fresh subprocess (clean peak-memory numbers, own MLflow run)."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent


def run_train(overrides, config="base.yaml", mlflow=True):
    cmd = [sys.executable, str(HERE / "train.py"), "--config", str(LAB / "configs" / config),
           "--set", *overrides]
    if not mlflow:
        cmd.append("--no-mlflow")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=LAB.parent)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-3000:])
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])
