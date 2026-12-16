"""Make the MLflow store portable and export a table of all runs.
- MLflow saves artifact locations as absolute file:// paths of the machine that ran the
  training; they are rewritten to paths relative to the repository root, so
  `mlflow ui --backend-store-uri sqlite:///lab06/mlruns/mlflow.db` (run from the repo root)
  shows the artifacts on any computer.
- writes results/mlflow_runs.csv (one row per run: name, status, key params and metrics)."""
import os
import sqlite3
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LAB_DIR

DB = LAB_DIR / "mlruns" / "mlflow.db"


def make_relative():
    abs_prefix = (LAB_DIR / "mlruns" / "artifacts").as_uri()
    con = sqlite3.connect(DB)
    n1 = con.execute("UPDATE experiments SET artifact_location = REPLACE(artifact_location, ?, ?)",
                     (abs_prefix, "lab06/mlruns/artifacts")).rowcount
    n2 = con.execute("UPDATE runs SET artifact_uri = REPLACE(artifact_uri, ?, ?)",
                     (abs_prefix, "lab06/mlruns/artifacts")).rowcount
    con.commit()
    con.close()
    print(f"rewrote artifact paths: {n1} experiments, {n2} runs")


def export_table():
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{DB}")
    df = mlflow.search_runs(experiment_names=["lab06-fashion-cnn"], order_by=["start_time ASC"])
    cols = {"tags.mlflow.runName": "run_name", "status": "status", "run_id": "run_id",
            "params.optim.name": "optimizer", "params.optim.lr": "lr",
            "params.scheduler.name": "scheduler", "params.data.batch_size": "batch_size",
            "params.data.num_workers": "num_workers", "params.optim.grad_accum_steps": "grad_accum",
            "params.train.epochs": "epochs", "params.train.resume_from": "resume_from",
            "metrics.val_acc": "last_val_acc", "metrics.best_val_acc": "best_val_acc",
            "metrics.test_accuracy": "test_acc", "metrics.throughput_samples_s": "last_throughput_samples_s"}
    out = df[[c for c in cols if c in df.columns]].rename(columns=cols)
    out.round(4).to_csv(LAB_DIR / "results" / "mlflow_runs.csv", index=False)
    print(out.drop(columns=["run_id"]).round(4).to_string(index=False))


if __name__ == "__main__":
    make_relative()
    export_table()
