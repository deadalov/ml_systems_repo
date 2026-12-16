"""Task 6: append one JSON line per request to logs/requests.jsonl:
time, input hash, prediction, confidence, latency (+ input mean for drift, model version)."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


class RequestLogger:
    def __init__(self, log_dir=None):
        self.dir = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "requests.jsonl"
        self.lock = threading.Lock()
        self.allow_fake_time = os.environ.get("SIMULATION_MODE") == "1"

    def log(self, *, input_hash, prediction, confidence, latency_ms, input_mean,
            model_version, simulated_time=None):
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        if simulated_time and self.allow_fake_time:
            ts = simulated_time
        rec = {"time": ts, "input_hash": input_hash, "prediction": prediction,
               "confidence": round(confidence, 6), "latency_ms": round(latency_ms, 4),
               "input_mean": round(input_mean, 6), "model_version": model_version}
        line = json.dumps(rec)
        with self.lock:
            with open(self.path, "a") as f:
                f.write(line + "\n")
