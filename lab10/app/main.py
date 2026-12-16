"""Task 2: FastAPI inference service.
Run from lab10/:  uvicorn app.main:app --host 0.0.0.0 --port 8000
- model is loaded ONCE at startup (lifespan), not per request
- POST /predict  {"pixels": [[28 floats in 0..1] x 28]}  -> 10 class probabilities
- GET  /health   -> status + model version
- every invalid input returns HTTP 400 with a clear message
- every prediction is logged to logs/requests.jsonl (task 6)"""
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, List

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.model import (CLASS_NAMES, InputError, input_hash, load_model, predict_proba,
                       preprocess, validate_image)
from app.request_log import RequestLogger

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, meta = load_model()
    STATE["model"], STATE["meta"] = model, meta
    STATE["logger"] = RequestLogger(os.environ.get("LOG_DIR"))
    STATE["loaded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    STATE["load_count"] = STATE.get("load_count", 0) + 1
    yield
    STATE.clear()


app = FastAPI(title="Fashion-MNIST classifier", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    pixels: Any = Field(..., description="28x28 list of float32 grayscale values in [0, 1] (pixel/255)")


class PredictResponse(BaseModel):
    predicted_class: int
    label: str
    confidence: float
    probabilities: List[float]
    model_version: str


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    # FastAPI's default is 422; the lab asks for clear 400 errors
    msgs = [f"{'.'.join(str(p) for p in e.get('loc', []))}: {e.get('msg')}" for e in exc.errors()]
    return JSONResponse(status_code=400, content={"error": "invalid request body", "details": msgs})


@app.exception_handler(InputError)
async def bad_input(request: Request, exc: InputError):
    return JSONResponse(status_code=400, content={"error": "invalid image", "details": [str(exc)]})


@app.get("/health")
def health():
    ready = "model" in STATE
    meta = STATE.get("meta", {})
    return {"status": "ok" if ready else "loading", "model_loaded": ready,
            "model_version": meta.get("model_version"), "loaded_at": STATE.get("loaded_at")}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    t0 = time.perf_counter()
    arr = validate_image(req.pixels)                  # raises InputError -> 400
    probs = predict_proba(STATE["model"], preprocess(arr))[0]
    cls = int(probs.argmax())
    latency_ms = (time.perf_counter() - t0) * 1000
    version = STATE["meta"]["model_version"]
    STATE["logger"].log(
        input_hash=input_hash(arr), prediction=cls, confidence=float(probs[cls]),
        latency_ms=latency_ms, input_mean=float(arr.mean()), model_version=version,
        # only the drift simulation may set a fake clock (needs SIMULATION_MODE=1)
        simulated_time=request.headers.get("x-simulated-time"))
    return PredictResponse(predicted_class=cls, label=CLASS_NAMES[cls],
                           confidence=float(probs[cls]),
                           probabilities=[float(p) for p in probs], model_version=version)
