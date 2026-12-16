"""Task 4: Locust load test for POST /predict.
Each simulated user sends requests back-to-back (no wait), so #users = concurrency.
Exact per-request latencies are also saved (Locust's own CSV rounds them to whole ms)."""
import json
import os
import random
from pathlib import Path

import numpy as np
from locust import events
from locust.contrib.fasthttp import FastHttpUser
from locust import task, constant

FIXTURE = Path(__file__).resolve().parent / "tests" / "fixtures" / "test_1000.npz"
_imgs = np.load(FIXTURE)["images"]
PAYLOADS = [json.dumps({"pixels": (im / 255.0).round(4).tolist()}) for im in _imgs[:200]]
LATENCIES = []


@events.request.add_listener
def _record(request_type, name, response_time, response_length, exception, **kw):
    if exception is None:
        LATENCIES.append(response_time)


@events.quitting.add_listener
def _dump(environment, **kw):
    out = os.environ.get("LOCUST_LAT_OUT")
    if out:
        np.save(out, np.array(LATENCIES, dtype=np.float64))


class PredictUser(FastHttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post("/predict", data=random.choice(PAYLOADS),
                         headers={"Content-Type": "application/json"})
