"""FastAPI inference service.

    PLANTDX_MODEL_DIR=artifacts/<run> uv run uvicorn plantdx.serve.app:app --port 8000

Env:
  PLANTDX_MODEL_DIR    directory with model_{fp32,int8}.onnx + meta.json (required)
  PLANTDX_VARIANT      int8 | fp32                       (default fp32)
  PLANTDX_MAX_BATCH    max dynamic batch size, 1 = off   (default 1: on CPU, ORT already uses all cores at
                       batch 1 and batching only added queueing delay in our benchmarks; raise it on GPU)
  PLANTDX_MAX_WAIT_MS  max time to wait filling a batch  (default 5)
  PLANTDX_MAX_QUEUE    queued requests before 503        (default 512)
  PLANTDX_THREADS      ORT intra-op threads, 0 = auto    (default 0)
  PLANTDX_DRAFT_DECODE 1 = reduced-scale JPEG decode     (default 1)
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.concurrency import run_in_threadpool

from plantdx.serve.batcher import DynamicBatcher, QueueFull
from plantdx.serve.preprocess import BadImage, decode, preprocess

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DRAFT_DECODE = os.environ.get("PLANTDX_DRAFT_DECODE", "1") == "1"

REQUESTS = Counter("plantdx_requests_total", "Prediction requests", ["status"])
LATENCY = Histogram(
    "plantdx_request_seconds", "End-to-end request latency", buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5)
)
BATCH_SIZE = Histogram("plantdx_batch_size", "Dynamic batch size", buckets=(1, 2, 4, 8, 16, 32, 64))
INFER_SECONDS = Histogram(
    "plantdx_infer_seconds", "Model time per batch", buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25)
)
QUEUE_SECONDS = Histogram(
    "plantdx_queue_wait_seconds",
    "Oldest item's wait before its batch ran",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5),
)
CONFIDENCE = Histogram(
    "plantdx_confidence",
    "Calibrated top-1 confidence (drift signal)",
    buckets=tuple(np.linspace(0.1, 1.0, 10).round(2)),
)
ABSTAINED = Counter("plantdx_abstained_total", "Predictions below the confidence threshold")


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Model:
    def __init__(self, model_dir: Path, variant: str, threads: int = 0):
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.variant = variant
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(
            str(model_dir / f"model_{variant}.onnx"), so, providers=["CPUExecutionProvider"]
        )
        self.classes = self.meta["classes"]

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {"input": x})[0]

    def prepare(self, data: bytes) -> np.ndarray:
        # JPEG draft decode: 1.7x faster preprocessing on PlantDoc, 98.2% prediction agreement with
        # full decode, -0.12 pt accuracy (scripts/bench_preprocess.py). Disable with PLANTDX_DRAFT_DECODE=0.
        min_side = int(self.meta["img_size"] * 256 / 224) if DRAFT_DECODE else None
        return preprocess(decode(data, min_side), self.meta["img_size"], self.meta["mean"], self.meta["std"])


def _record_batch(size: int, infer_s: float, wait_s: float) -> None:
    BATCH_SIZE.observe(size)
    INFER_SECONDS.observe(infer_s)
    QUEUE_SECONDS.observe(wait_s)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.environ["PLANTDX_MODEL_DIR"])
    model = Model(model_dir, os.environ.get("PLANTDX_VARIANT", "fp32"), int(os.environ.get("PLANTDX_THREADS", 0)))
    batcher = DynamicBatcher(
        model.infer,
        max_batch=int(os.environ.get("PLANTDX_MAX_BATCH", 1)),
        max_wait_ms=float(os.environ.get("PLANTDX_MAX_WAIT_MS", 5)),
        max_queue=int(os.environ.get("PLANTDX_MAX_QUEUE", 512)),
        on_batch=_record_batch,
    )
    model.infer(np.zeros((1, 3, model.meta["img_size"], model.meta["img_size"]), np.float32))  # warm-up
    batcher.start()
    app.state.model, app.state.batcher = model, batcher
    yield
    await batcher.stop()


app = FastAPI(title="plantdx", version="0.2.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/readyz")
async def readyz():
    b = getattr(app.state, "batcher", None)
    if b is None or not b.running:
        raise HTTPException(503, "not ready")
    return {"status": "ready", "queue_depth": b.queue.qsize()}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/model")
async def model_info():
    m = app.state.model
    keys = ("model_name", "img_size", "temperature", "abstain_below", "train_commit", "export_commit")
    return {
        **{k: m.meta.get(k) for k in keys},
        "variant": m.variant,
        "num_classes": len(m.classes),
        "sha256": m.meta.get(f"{m.variant}_sha256"),
        "max_batch": app.state.batcher.max_batch,
    }


@app.post("/v1/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3):
    t0 = time.perf_counter()
    model: Model = app.state.model
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        REQUESTS.labels("too_large").inc()
        raise HTTPException(413, "image larger than 10 MB")
    try:
        x = await run_in_threadpool(model.prepare, data)
    except BadImage as e:
        REQUESTS.labels("bad_image").inc()
        raise HTTPException(422, str(e)) from e
    try:
        logits = await app.state.batcher.submit(x)
    except QueueFull as e:
        REQUESTS.labels("overloaded").inc()
        raise HTTPException(503, "server overloaded, retry later", headers={"Retry-After": "1"}) from e
    probs = softmax(logits / model.meta["temperature"])
    top = np.argsort(-probs)[: max(1, min(top_k, len(probs)))]
    conf = float(probs[top[0]])
    abstain = conf < model.meta["abstain_below"]
    CONFIDENCE.observe(conf)
    if abstain:
        ABSTAINED.inc()
    REQUESTS.labels("ok").inc()
    elapsed = time.perf_counter() - t0
    LATENCY.observe(elapsed)
    crop, _, disease = model.classes[int(top[0])].partition("___")
    return {
        "prediction": model.classes[int(top[0])],
        "crop": crop,
        "condition": disease.replace("_", " ").strip(),
        "confidence": conf,
        "abstain": abstain,
        "message": "Low confidence: retake the photo with one leaf filling the frame." if abstain else None,
        "top_k": [{"label": model.classes[int(i)], "prob": float(probs[i])} for i in top],
        "latency_ms": elapsed * 1000,
        "model": {"variant": model.variant, "sha256": model.meta.get(f"{model.variant}_sha256", "")[:12]},
    }
