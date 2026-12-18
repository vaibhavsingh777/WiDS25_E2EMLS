# plantdx: plant disease diagnosis, from lab accuracy to field reliability

An end-to-end ML system for classifying 38 crop and leaf-condition classes across 14 crops. Version 1 of this
project (WiDS 2025, kept in [`legacy/`](legacy/)) reported 97% accuracy on PlantVillage. This
rebuild asks the question an ML engineer should ask next: **does that number survive real field
photos, and can the model be served cheaply and safely?**

## Run the browser demo

From the repository root, start the app with the local FP32 MobileNetV3 export used in the browser smoke test.

```bash
PLANTDX_MODEL_DIR=artifacts/20261211-022722_mnv3_bgaug \
  uv run uvicorn plantdx.serve.app:app --host 127.0.0.1 --port 8000
```

Open [the local demo](http://127.0.0.1:8000/), choose a JPG, PNG or WebP up to 10 MiB, and select **Analyze leaf**. The page displays the leading crop and condition with three ranked scores. When confidence falls below the model threshold, follow the retake prompt and photograph one leaf in focus. High confidence can still accompany a wrong prediction on field images. Press **Ctrl+C** in the serving terminal to stop.

On a fresh checkout, supply an export directory containing `model_fp32.onnx` and its matching `meta.json`. The [quick start](#quick-start) includes the export command for an existing checkpoint.

## Field evaluation and model choice

**MobileNetV3 serves the demo.** In the short four-worker CPU test at eight concurrent clients it completed 360 requests/s with 54.9 ms p99 latency. The tested DINOv2-S checkpoint completed 83.7 requests/s with 163.9 ms p99. Sustained shared-host timings varied, so these figures describe that setup. [Serving measurements](docs/DECISIONS.md)

**DINOv2-S is the field-accuracy candidate.** Across three matched seeds, scale and multi-leaf augmentation raised mean PlantDoc accuracy from 43.70% to 45.63%. Healthy-leaf disease false alarms fell for every seed, but still affected 44.27–48.17% of healthy images. The executed report includes full-benchmark metrics and an offline, reproducible 200-image sample. [Prediction report](report.ipynb) · [PlantDoc image audit](notebooks/PlantDoc_EDA.ipynb)

**The apple evaluation gave mixed results.** On 1,108 healthy or scab apple images, accuracy changed from 74.73% to 74.64% for one seed and from 76.71% to 78.79% for the other. PlantDoc informed recipe selection, and overlap between the apple images and earlier datasets remains unchecked. The apple result supports a conclusion limited to those two classes and seeds. [Validation record](docs/DECISIONS.md#apple-field-validation-results)

## Results (all numbers from committed code; run directories listed in `docs/RESULTS.md`)

**1. Lab accuracy does not transfer to the field.** MobileNetV3-Large (ImageNet-pretrained), 6 epochs,
group-aware split. PlantDoc is never seen in training, tuning or calibration.

| Model | PlantVillage test acc / macro-F1 | PlantDoc acc / macro-F1 | PlantDoc acc, restricted to its 28 classes |
|---|---|---|---|
| Baseline | 99.67% / 0.995 | **22.5%** / 0.216 | 25.6% |
| + background replacement (p=0.5) | 99.52% / 0.994 | **24.9%** / 0.239 | 29.0% |

One seed per arm (±0.85 pt binomial SE on PlantDoc alone): the +2.4 pt gain is suggestive, not
established. Per-class analysis shows *where* the shortcut lives. Healthy blueberry, raspberry,
peach and strawberry field photos collapse into `Strawberry___Leaf_scorch`, and corn blight and rust
collapse into gray leaf spot, with or without background replacement. So the background is
not the main shortcut; scale and multi-leaf scenes are (see roadmap).

**1b. The pretrained representation matters more than fine-tuning.** Linear probe (frozen backbone,
logistic-regression head, weight decay chosen on PlantVillage val NLL; no augmentation; 224 px). Same splits,
same PlantDoc set.

| Frozen backbone + linear head | Params | PlantVillage test acc | PlantDoc acc / macro-F1 | PlantDoc acc@50% coverage |
|---|---|---|---|---|
| MobileNetV3-L (ImageNet supervised) | 4M | 98.2% | 17.9% / 0.155 | 22.2% |
| CLIP ViT-B/16 (OpenAI) | 86M | 98.9% | 30.0% / 0.278 | 38.5% |
| DINOv2 ViT-S/14 | 22M | 98.8% | **40.5%** / 0.385 | 51.6% |
| DINOv2 ViT-B/14 | 86M | 99.3% | **45.2%** / 0.413 | 58.3% |

A *frozen* DINOv2-S beats the *fully fine-tuned* MobileNetV3 on field photos by 18 pts (40.5% vs 22.5%) with
no field data at all; self-supervised features beat both supervised ImageNet and image–text (CLIP) features
at equal size. One run each; the gaps are 5–25× the binomial SE. Next: fine-tune DINOv2 without destroying
these features (LP-FT, layer-wise LR decay).

**2. In-domain calibration fails under distribution shift.** Temperature scaling fit on validation
(T≈0.47; the model was *under*-confident because of label smoothing + class weighting) cuts in-domain ECE
from 0.147 to 0.0025, but **raises** PlantDoc ECE from 0.26 to 0.57. A confidence-threshold abstain rule
tuned in-domain cannot be trusted on field data: accuracy on the 50% most-confident PlantDoc
predictions is only 33%.

**2b. Detecting field photos is easy; predicting field errors is not.** Three "is this unfamiliar?"
scores on frozen features, all fit on PlantVillage train, threshold set to keep 95% of PlantVillage *val*.
PlantDoc is used only to measure. (MSP = max softmax of the linear head, retrained on CPU; it reproduces the probe's
PlantDoc accuracy within 0.4 pt. kNN: k=10 fixed in advance, cosine.)

| Backbone | Score | AUROC lab vs field | Field photos let through at val threshold | Within PlantDoc: AUROC for spotting wrong predictions |
|---|---|---|---|---|
| DINOv2 ViT-B/14 | max softmax | 0.917 | 40.4% | **0.682** |
| | kNN distance | 0.962 | 15.1% | 0.595 |
| | Mahalanobis | **0.992** | **1.7%** | 0.584 |
| DINOv2 ViT-S/14 | max softmax | 0.880 | 51.0% | **0.669** |
| | Mahalanobis | **0.993** | **1.2%** | 0.608 |
| CLIP ViT-B/16 | Mahalanobis | 0.998 | 0.0% | 0.567 |
| MobileNetV3-L | kNN distance | 0.996 | 1.5% | 0.609 |

Feature distance separates lab from field photos almost perfectly, where softmax confidence lets 30–51% of
field photos through. But *among* field photos, distance barely predicts which answers are wrong; softmax
confidence does better. These are two different jobs, so the service needs both signals: a distance gate
("this doesn't look like anything I was trained on, retake or escalate"), which also serves as a drift monitor,
and confidence for ranking answers it does give. Honest consequence: a model trained only on lab photos would
correctly refuse ~98% of real field photos. The gate cannot fix the model; field data can (roadmap).

**3. INT8 is not free.** Static per-channel QDQ INT8 is 3.7× smaller (16.5 → 4.5 MB) and 1.7–2× faster per batch on CPU,
but costs 2.2 pts on PlantVillage and 5.1 pts on PlantDoc (MobileNetV3's hard-swish/SE blocks quantize poorly).
The service therefore ships fp32; mixed-precision or QAT is on the roadmap. fp32 ONNX matches PyTorch to 4e-6.

**4. Serving: measure before optimizing.** Load tests (Apple M5, 10 cores, PlantDoc photos up to 24 MP,
client on the same machine, so these are lower bounds):

| Configuration | Throughput | Bottleneck found |
|---|---|---|
| 1 worker, full JPEG decode | ~70 rps | preprocessing: 15 ms/image mean in one GIL-bound process (model: ~4 ms) |
| + JPEG draft decode | ~97 rps | 1.7× faster preprocessing, 98.2% prediction agreement, −0.12 pt accuracy (measured skew) |
| + 4 worker processes | ≥124 rps, p50 ~220 ms at 32 concurrent | single Python load generator (2 clients: +30% throughput, p99 2.3 s → 0.65 s) |
| Dynamic batching (max 32) | no gain; worse at 64 concurrent | on CPU, ORT already uses all cores at batch 1 (157 vs 176 img/s at b32); batching adds head-of-line delay |

Dynamic batching is implemented and tested, but **off by default on CPU**. It is the right tool on a GPU, not here.

## What's in here

| Area | What it does | Where |
|---|---|---|
| Data | Pinned dataset download; versioned, immutable manifests; near-duplicate detection (64-bit dHash, Hamming ≤ 4, pigeonhole index + union-find) so duplicates never straddle train/val/test | `scripts/download_data.sh`, `src/plantdx/data/manifest.py` |
| Robustness | Background-replacement augmentation: PlantVillage's segmented leaves are composited onto procedural clutter, to break the "uniform lab background" shortcut | `src/plantdx/data/dataset.py` |
| Training | Resumable trainer: atomic checkpoints, SIGTERM-safe, bit-exact resume (per-sample augmentation seeded by `(seed, epoch, idx)`, CPU+MPS RNG state saved), class-balanced loss, NaN guard, full run provenance | `src/plantdx/train.py`, `src/plantdx/runlog.py` |
| Evaluation | Macro-F1 / worst-class recall, not just accuracy; temperature scaling fit on validation only; ECE; selective accuracy (abstain on low confidence); out-of-domain test on **PlantDoc** field images | `src/plantdx/evaluate.py`, `src/plantdx/metrics.py` |
| Export | ONNX export with numerical parity check vs PyTorch; static INT8 (QDQ, per-channel) calibrated on training images only | `src/plantdx/export.py` |
| Serving | FastAPI + ONNX Runtime, multi-process; torch-free preprocessing verified identical to training (plus opt-out JPEG draft decode with measured skew); async dynamic batcher with bounded queue and load shedding (503); calibrated confidence + abstention; Prometheus metrics; slim non-root Docker image |  `src/plantdx/serve/`, `Dockerfile` |
| Load testing | Closed-loop async load generator; benchmark matrix {fp32, int8} × {batching off, on} × concurrency | `scripts/loadtest.py`, `scripts/bench_serving.sh` |
| CI | Lint, format, tests; check that the service imports without torch | `.github/workflows/ci.yml` |

## Quick start

```bash
uv sync                                   # Python 3.12, locked deps (torch on MPS/CUDA/CPU)
./scripts/download_data.sh                # PlantVillage (color+segmented) + PlantDoc, pinned commits
uv run python -m plantdx.data.manifest --version v2   # already committed; rebuild only to verify
uv run pytest -q

# train (writes runs/<timestamp>_<name>/ with git state, config, data hashes, logs, checkpoints)
uv run python -m plantdx.train --config configs/train/bgaug.yaml
uv run python -m plantdx.train --resume runs/<run_dir>          # after a crash / kill

# evaluate in-domain + PlantDoc, with calibration
uv run python -m plantdx.evaluate --checkpoint runs/<run_dir>/checkpoints/best.pt

# export ONNX fp32 + INT8, then serve
uv run python -m plantdx.export --checkpoint runs/<run_dir>/checkpoints/best.pt \
    --eval-summary runs/<eval_dir>/summary.json
PLANTDX_MODEL_DIR=artifacts/<run_dir> uv run uvicorn plantdx.serve.app:app --port 8000
curl -F file=@leaf.jpg localhost:8000/v1/predict

# container (service only, no torch)
docker build --build-arg MODEL_DIR=artifacts/<run_dir> -t plantdx-serve .
docker run -p 8000:8000 plantdx-serve
```

## API

`POST /v1/predict` (multipart `file`, optional `top_k`) returns:

```json
{"prediction": "Tomato___Late_blight", "crop": "Tomato", "condition": "Late blight",
 "confidence": 0.93, "abstain": false, "message": null,
 "top_k": [{"label": "Tomato___Late_blight", "prob": 0.93}, ...],
 "latency_ms": 7.4, "model": {"variant": "fp32", "sha256": "420653d21065"}}
```

`confidence` is temperature-calibrated. Below `abstain_below` the service still answers, but
flags the prediction and asks for a better photo rather than claiming certainty. Other
endpoints: `/healthz`, `/readyz`, `/metrics` (request latency, batch size, queue wait,
confidence histogram as a drift signal), `/v1/model`.

## Design notes

- **Why PlantDoc?** PlantVillage photos are single leaves on a uniform background in a lab.
  The v1 EDA found the background was nearly constant, which a CNN can use as a shortcut.
  PlantDoc has 2,572 in-the-wild photos; 28 of its classes map onto PlantVillage classes
  (`configs/plantdoc_to_plantvillage.json`). It is **never** used for training, tuning or
  calibration.
- **Why group-aware splits?** 545 images fall into 260 near-duplicate groups. A random split
  puts copies of the same leaf in both train and test and inflates the score.
- **Why macro-F1 and worst-class recall?** Classes range from 152 to 5,507 images.
  Accuracy hides a class the model never gets right.
- **Why build a dynamic batcher and then turn it off?** Batching is how GPU inference servers
  reach high throughput. On this CPU, the load test showed the model wasn't the bottleneck and
  ORT already saturated the cores at batch 1, so the measured answer was "not here". The batcher
  stays (tested, one env var) for GPU deployment.
- **Reproducibility.** Every run directory records the commit, the exact command, the
  resolved config, sha256 hashes of every manifest, the dependency lockfile, and the
  environment. Training refuses to start from uncommitted code (except `debug_` runs).

## Roadmap

- [x] Phase 1: data audit, leakage-free splits, resumable training, calibrated in- and out-of-domain evaluation
- [x] Phase 2: ONNX/INT8 export, FastAPI service, load testing, Docker, CI
- [x] Phase 1b (part 1): frozen-backbone linear probes (MobileNetV3, CLIP, DINOv2-S/B)
- [x] Shift detection on frozen features (MSP vs kNN vs Mahalanobis); system design doc (`docs/DESIGN.md`)
- [x] DINOv2-S fine-tuning, three-seed unfreezing comparison, and paired scale/multi-leaf augmentation evaluation
- [ ] Phase 2b: accuracy-aware INT8 (exclude SE/hard-swish, entropy calibration) or QAT; native load generator (k6/oha) on a separate machine
- [ ] Phase 3: federated learning with a hand-written gRPC FedAvg/FedProx server, non-IID (Dirichlet) clients, client dropout
- [ ] Phase 4: RAG agronomy assistant (classifier → retrieval over treatment guides → cited answer), Next.js frontend

## Data and licences

PlantVillage (Hughes & Salathé, 2015) and PlantDoc (Singh et al., 2020) are downloaded from their
public repositories at pinned commits; see their licences. No images are stored in this repo.
