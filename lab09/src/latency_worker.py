"""One benchmark run in a fresh process (so the cold start is real).
Usage: python latency_worker.py torch|onnx  -> prints JSON to stdout.
Protocol: one fixed test image (seed 42), warm-up 10, repetitions 100, batch size 1."""
import json
import sys
import time

t_start = time.perf_counter_ns()

import numpy as np
import torch

from common import (SEED, WARMUP, REPS, DEFAULT_THREADS, MODEL_DIR, get_model,
                    load_fashion_mnist, time_calls)


def main(backend):
    torch.set_num_threads(DEFAULT_THREADS)
    _, _, Xte, _ = load_fashion_mnist()
    idx = np.random.RandomState(SEED).randint(len(Xte))
    x = Xte[idx:idx + 1].contiguous()

    if backend == "torch":
        model = get_model()
        def call():
            with torch.inference_mode():
                return model(x)
    elif backend == "onnx":
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = DEFAULT_THREADS
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(MODEL_DIR / "fashion_cnn.onnx"), so,
                                    providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        xn = x.numpy()
        def call():
            return sess.run(None, {name: xn})
    else:
        raise ValueError(backend)

    t_ready = time.perf_counter_ns()
    warm, meas = time_calls(call, WARMUP, REPS)
    print(json.dumps({
        "backend": backend,
        "startup_ms": (t_ready - t_start) / 1e6,   # imports + data + model load
        "warmup_ms": warm.tolist(),
        "measured_ms": meas.tolist(),
    }))


if __name__ == "__main__":
    main(sys.argv[1])
