# System design: plant-disease diagnosis service

This document describes how the service would run for real users, which parts exist today, and
which are planned. Measured numbers come from the runs listed in `docs/RESULTS.md`; anything
labeled **assumption** is an estimate, not a measurement.

## 1. Requirements

| | Target | Why |
|---|---|---|
| Functional | Photo in → disease + calibrated confidence, or an explicit "can't tell, retake the photo" | A wrong confident answer costs a farmer a crop; a refusal costs a retake |
| Latency | p99 < 1 s end to end on a mobile connection; server-side p99 < 300 ms | Interactive use in the field |
| Throughput | 350 req/s peak (see §4) | Sized for a national advisory app |
| Availability | 99.9% for predict; degrade, never fail open | Stateless replicas behind a load balancer |
| Correctness | No model ships unless it matches or beats the current one on PV test **and** PlantDoc | Field accuracy is the real metric (22.5% → 45.2% so far) |
| Privacy | Images stored only with consent; no PII in logs | Photos can contain faces, locations (EXIF GPS) |

## 2. Architecture

```mermaid
flowchart LR
  subgraph Client
    A[Next.js web / mobile<br/>resize to 512px + strip EXIF]
  end
  subgraph Edge
    B[CDN + rate limiter<br/>per-IP / per-key token bucket]
  end
  subgraph Inference["Inference tier (stateless, N replicas)"]
    C[FastAPI + uvicorn workers<br/>bounded queue, 503 on overload]
    D[ONNX Runtime model<br/>+ shift gate on embedding]
  end
  subgraph Lifecycle["Model lifecycle (async)"]
    E[(Object store<br/>artifacts by sha256)]
    F[(Postgres<br/>predictions, feedback)]
    G[Retrain + offline eval gate<br/>PV test + PlantDoc]
    H[Shadow → canary → promote]
  end
  A --> B --> C --> D
  D -. load at startup .-> E
  C -. async log .-> F
  F --> G --> E --> H --> C
```

**Exists today:** the inference tier (`src/plantdx/serve/`): bounded queue with load shedding,
optional dynamic batcher, multi-process workers, Prometheus metrics, `/healthz` + `/readyz`,
Docker image without torch, model metadata with sha256. **Planned:** client, edge rate limiting,
shift gate in the service, feedback store, registry and rollout.

## 3. Request path and where the time goes

Measured on an Apple M5 (10 cores), fp32 MobileNetV3, PlantDoc photos up to 24 MP:

| Step | Cost | Note |
|---|---|---|
| JPEG decode + resize | 15.2 ms mean full decode, 9.0 ms with JPEG draft decode | **The bottleneck.** Python, holds the GIL |
| Model (ORT, batch 1) | 6.4 ms | Uses all cores via intra-op threads |
| Single process | ~70 → ~97 rps | Limited by GIL-bound decode |
| 4 processes × 2 ORT threads | ≥124 rps, p50 ~220 ms at 32 concurrent | Lower bound: the Python load generator itself saturates |

Design consequences:

1. **Move decode cost to the client.** Resizing to 512 px in the browser before upload sends
   ~45× fewer pixels for a 12 MP photo and makes server decode a small fixed cost. This is cheaper than any server-side optimization.
2. **Processes, not threads**, for CPU-bound Python. One ORT session per process; ORT threads
   per process × processes ≈ cores, otherwise threads compete for cores.
3. **Dynamic batching only on GPU.** On CPU, ORT at batch 1 already uses every core (157 img/s
   vs 176 at batch 32), so batching only adds queueing delay. On a GPU, batch 1 leaves the device
   mostly idle and batching is the main throughput lever. The batcher is implemented and tested,
   and off by default (`PLANTDX_MAX_BATCH=1`).
4. **Backpressure over unbounded queues.** A full queue returns 503 immediately; the client
   retries with jittered backoff. Unbounded queues turn overload into timeouts for everyone.

## 4. Capacity estimate

**Assumption:** 1 M daily active users × 3 photos/day = 3 M requests/day ≈ 35 req/s average;
peak = 10× average = **350 req/s**.

- Measured server throughput: ≥124 req/s on 10 cores ≈ **12 req/s per core** (conservative; the
  load generator was the limit). Per-request CPU is ~15 ms (9 ms decode + 6 ms model), so the
  theoretical ceiling is ~65 req/s per core; the gap is HTTP, multipart parsing and Python overhead.
- With client-side resize, decode drops to ~2 ms (**assumption**, 512 px JPEG), so ~8 ms CPU per
  request.
- Peak 350 req/s at 12 req/s/core ≈ 30 cores ≈ **8 replicas × 4 vCPU**, plus headroom of 50% for a
  replica loss and deploys ≈ 12 replicas. Autoscale on queue depth and p99, not CPU alone.
- Model memory: 16.5 MB fp32 ONNX per process; 4 processes per replica ≈ 70 MB of weights. Memory
  is not a constraint for MobileNetV3.

**The DINOv2 trade-off.** DINOv2-B doubles field accuracy (45.2% vs 22.5%), but costs roughly
100× the FLOPs of MobileNetV3 (~23 vs ~0.22 GFLOPs at 224 px). On CPU that turns ~12 replicas
into hundreds. Three options, in order of preference:

1. Distill DINOv2 into a small student on PlantVillage + unlabeled field-style images, and serve the student on CPU.
2. Serve DINOv2-S (22 M params, 40.5%) on GPU with the dynamic batcher, where batching pays off.
3. Two-stage cascade: the cheap model answers when confident and in-distribution; uncertain cases go to the large model.

The decision needs one more measurement each: student accuracy on PlantDoc, and GPU latency and throughput at batch sizes 1 to 64.

## 5. Knowing when not to answer

Temperature scaling fit on PlantVillage val makes PlantDoc predictions **more** over-confident
(ECE 0.26 → 0.57), so a confidence threshold alone cannot gate field photos. Measured on frozen
DINOv2-B features (README §2b), with thresholds set on PlantVillage val only:

| Score | Lab-vs-field AUROC | Field photos let through | Spots wrong answers within field photos (AUROC) |
|---|---|---|---|
| Max softmax | 0.917 | 40.4% | 0.682 |
| Mahalanobis distance | 0.992 | 1.7% | 0.584 |

So the service uses **two signals for two decisions**:

1. **Gate (Mahalanobis distance on the embedding):** "is this input like the training data?" If not,
   return `abstain: out_of_distribution` with a retake hint, instead of a confident wrong answer.
   Cost: one 768×768 matrix-vector product per class mean, which is negligible next to the backbone.
   The same score, aggregated per hour, is the **data drift monitor**.
2. **Confidence (calibrated softmax):** ranks answers that pass the gate. It is the better error predictor among field photos.

Consequence for the roadmap: with today's lab-only model, the gate would refuse ~98% of real field
photos. That is the correct behavior, and it also shows the next investment is field data
(consented user photos via the feedback loop), not more model tuning.

## 6. Model lifecycle

1. **Artifacts are immutable and content-addressed**: `model_fp32.onnx` + `meta.json` (classes,
   preprocessing, temperature, training commit, data hashes, sha256). The service reports the
   sha256 on every response, so every prediction is traceable to a training run.
2. **Offline gate** in CI before any deploy: accuracy and macro-F1 on PV test and PlantDoc, ECE,
   ONNX/PyTorch parity (< 1e-3), latency at batch 1. Must not regress versus production.
3. **Shadow**: the candidate gets a copy of live traffic and its answers are logged, not returned.
   Compare agreement and the confidence distribution with production.
4. **Canary**: 5% of traffic, watch error rate, p99 and abstain rate; automatic rollback if any
   breaches its SLO for 10 minutes.
5. **Rollback is a pointer change** to the previous sha256. No rebuild.

## 7. Monitoring

| Signal | Source | Alert when |
|---|---|---|
| p50/p99 latency, 5xx, 503 rate | Prometheus histograms (exist) | p99 > 300 ms or 503 > 1% for 5 min |
| Queue depth, batch size, inference time | Prometheus (exist) | Queue near limit → scale out |
| Confidence distribution, abstain rate | Prometheus (exist) | Shift from the 7-day baseline |
| Embedding shift score (Mahalanobis) | Shift gate (planned; measured offline, §5) | Fraction "unfamiliar" rises → data drift |
| Field accuracy | User corrections (planned) | Weekly; labeled sample feeds retraining |

## 8. Failure modes

| Failure | Effect | Mitigation |
|---|---|---|
| Traffic spike | Queue fills | 503 + client backoff; autoscale on queue depth |
| Huge or malicious image | Memory blow-up | 10 MB upload cap; 40 MP decompression-bomb guard (exist) |
| Corrupt image | Crash | 422 with a message (exists, tested) |
| Field photo far from training data | Confident wrong answer | Shift gate → "retake photo" (planned, §5) |
| Bad model deploy | Accuracy drop | Offline gate + shadow + canary + pointer rollback |
| Replica crash mid-request | Request lost | Stateless replicas; client retries are safe because predict is idempotent |
| Slow model load at startup | Traffic hits a cold replica | `/readyz` returns 503 until the session is warmed (exists) |

## 9. What breaks first at 10× (3,500 req/s)

1. **Cost of CPU inference** (~120 replicas). Move to GPU with batching, or the distilled model.
2. **The feedback write path.** Logging every prediction synchronously to Postgres adds latency
   and a dependency. Write to a queue (Kafka/SQS) and batch-insert asynchronously; the predict path must never block on it.
3. **Image storage.** 30 M images/day at ~100 KB is ~3 TB/day: store only consented, sampled or
   low-confidence images, with a retention policy.
