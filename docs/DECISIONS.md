# PlantDX decisions and interview notes

Updated 2026-12-15. This record covers the choices that shaped the project, the measurements behind them, and the evidence still needed before changing what the service ships.

## 1. Start with a baseline, then test whether it transfers

In v1, PCA reduced flattened image features from **12,288 to 150**. The linear SVM reached **66.18%** accuracy and Random Forest reached **68.53%**. A scratch CNN reached **~99.5% training** and **~88% validation** accuracy, which motivated reusing pretrained features. MobileNetV2 transfer learning reached **97.34% PlantVillage validation accuracy**. The separate three-client Flower/FedAvg simulation reached **95.87%** after three rounds and **97.38%** in the ten-round follow-up. Saved weights and a Streamlit dashboard made those experiments inspectable. This was a simulation of decentralized training. It did not establish formal privacy guarantees. [v1 results](../legacy/README.md)

For v2, PlantVillage supplies controlled leaf images for training, validation, and lab testing. PlantDoc adds **2,572** field-style photos with varied lighting, framing, and backgrounds. Mapping **28 shared crop–condition classes** lets us evaluate familiar diagnoses in a different image distribution. PlantDoc is held out from training, checkpoint selection, and calibration. [Evaluation design](../README.md#design-notes)

| Decision | Evidence and consequence |
|---|---|
| Split by near-duplicate group | Found **545 images in 260 groups** using perceptual hashing. Kept each group in one split to reduce leakage from near-identical leaves. |
| Report macro-F1 and per-class recall alongside accuracy | PlantVillage class sizes range from **152 to 5,507**. Macro-F1 gives each class equal weight, and per-class recall exposes failures on rare classes. |
| Report full-output and shared-label field accuracy | MobileNetV3-L reached **99.67% / 0.995 macro-F1** on the lab test and **22.5% / 0.216** on PlantDoc. Restricting predictions to the shared labels raised PlantDoc accuracy to **25.6%**. The remaining gap can reflect image conditions, class prevalence, and labeling differences. |
| Treat v1 as historical context | The **97.34%** MobileNetV2 validation score and **99.67%** MobileNetV3 test score use different splits. A head-to-head comparison needs MobileNetV2 on the v2 splits and the same field evaluation. |

[Dataset and benchmark details](../README.md) · [Run provenance](RESULTS.md)

## 2. Test augmentation and pretrained representations separately

- **Background replacement.** Composited segmented leaves onto procedural backgrounds with probability **0.5** to test whether background cues explained the transfer gap. PlantDoc accuracy moved **22.5% → 24.9%** and macro-F1 moved **0.216 → 0.239**. PlantVillage test accuracy moved **99.67% → 99.52%**. Each arm used one seed, and the experiment cannot quantify training variance. Persistent confusions between visually similar classes motivated further investigation of framing, scale, and scenes with multiple leaves. [Augmentation results](../README.md#results-all-numbers-from-committed-code-run-directories-listed-in-docsresultsmd)
- **Frozen probes.** Kept input resolution and evaluation splits fixed and fit a linear head on each frozen backbone. Chose head weight decay using PlantVillage validation negative log-likelihood. PlantDoc accuracy was **17.9%** for MobileNetV3-L, **30.0%** for CLIP-B, **40.5%** for DINOv2-S, and **45.2%** for DINOv2-B. That made DINOv2 the next model family to investigate. The original runs compare whole pretrained representations, including differences in training data, objective, and architecture. [Probe provenance](RESULTS.md)
- **DINOv2-S fine-tuning.** Started with one head-only epoch, then unfroze the backbone for five epochs and used layer-wise learning-rate decay (**0.65**) to update earlier blocks more conservatively. Compared the recipe with the frozen probe using seeds **1234, 2345, and 3456** on **8,162 PlantVillage test** images and **2,572 PlantDoc** images. LP-FT also changes the head training recipe and uses augmentation. A matched head-only arm would isolate the contribution of unfreezing. [Fine-tuning config](../configs/train/dinov2_s_lpft.yaml) · [Kaggle comparison, commit `bdfce5e`](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-comparison)

| Three-seed metric | Frozen DINOv2-S | Fine-tuned DINOv2-S | Change |
|---|---:|---:|---:|
| PlantVillage test accuracy | 98.82% | 99.22% | +0.40 percentage points |
| PlantDoc accuracy | 40.62% ± 0.25 points | 40.73% ± 0.74 points | +0.12 percentage points |
| PlantDoc macro-F1 | 0.3867 | 0.3935 | +0.0068 |
| PlantDoc accuracy at 50% coverage | 51.63% | 54.20% | +2.57 percentage points |

The ± values are sample standard deviations across seeds on the same test set. Paired PlantDoc accuracy changes were **+0.54, −0.58, and +0.39 points**. The clearest gain was accuracy among the most confident half, which improved for all three seeds. Overall field accuracy was essentially flat. Accuracy at 50% coverage ranks the evaluation images by calibrated confidence. A threshold fixed before deployment can yield a different coverage rate on new data. [Metric implementation](../src/plantdx/evaluate.py) · [Kaggle comparison](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-comparison)

### What fine-tuning changed on PlantDoc

Rejoined the frozen and fine-tuned predictions by image path and verified identical labels for all **2,572 images** in all three seed pairs. Averages across seeds expose a trade-off hidden by the **+0.12-point** change in overall accuracy. [Prediction provenance, commit `bdfce5e`](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-comparison)

| Metric | Frozen DINOv2-S | Fine-tuned DINOv2-S |
|---|---:|---:|
| Correct crop, ignoring condition | 70.66% | 65.09% |
| Correct crop and condition on healthy images (847 images) | 42.38% | 33.10% |
| Correct crop and condition on diseased images (1,725 images) | 39.75% | 44.48% |
| Healthy images assigned a disease label, any crop | 33.84% | 49.90% |

Fine-tuning gained **245** correct predictions on diseased images and lost **236** on healthy images across the three seeds. Gains included corn common rust (**5.17% → 30.46%** recall, 116 images) and tomato early blight (**40.15% → 60.61%**, 88 images). Healthy bell pepper (**81.97% → 49.18%**, 61 images) and raspberry (**79.83% → 57.14%**, 119 images) regressed. Across all six fitted models, **1,070 images** were missed every time. These are descriptive comparisons on the same field set.

**Next ML experiment.** Match the fine-tuning recipe's data, classifier loss, augmentation, and validation rules while comparing a head-only control, partial backbone unfreezing, and full unfreezing. Track overall macro-F1, crop accuracy, and healthy-to-disease error together to see whether retaining more pretrained features preserves crop recognition. The existing frozen probe and LP-FT differ in several training choices, so this analysis does not isolate unfreezing as the cause. PlantDoc has already guided the hypothesis. Reserve a fresh field holdout for the final comparison.

The first controlled pilot uses seed `1234` and the same six-epoch DINOv2-S recipe in all three arms. All start with one head-only epoch. The head-only control stays frozen, the partial arm unfreezes the final four ViT blocks and output normalization, and the full arm unfreezes the whole backbone. A local DINOv2-S gradient check confirmed that the three arms update **2, 60, and 176 parameter tensors**, respectively, after warmup. A launcher dry run verified routing for all three arms and the PlantDoc crop and healthy-leaf metrics. Kaggle accepted version 1 at commit `3b79343`. The one-seed pilot will screen for directional effects. [Shared configuration](../configs/train/dinov2_s_lpft.yaml) · [Private Kaggle pilot](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-unfreeze)

### Controlled unfreezing pilot results

Kaggle completed all three six-epoch arms at **3,558 steps each**. Checkpoints were selected by PlantVillage validation macro-F1, which was **0.9091**, **0.9912**, and **0.9924** for head-only, last four blocks, and full unfreezing respectively. [Kaggle pilot logs](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-unfreeze)

| Arm | PlantVillage test accuracy | PlantDoc accuracy | PlantDoc macro-F1 | PlantDoc crop accuracy | Healthy assigned a disease |
|---|---:|---:|---:|---:|---:|
| Head only | 92.44% | 41.84% | 0.3964 | 70.45% | 34.95% |
| Last four blocks and output norm | 99.20% | 42.77% | 0.4014 | 67.38% | 51.59% |
| Full unfreezing | 99.31% | 41.02% | 0.3935 | 65.28% | 51.12% |

Partial unfreezing gained **1.75 percentage points** in PlantDoc accuracy and **2.10 points** in crop accuracy over full unfreezing. Its healthy-leaf false alarm rate was **0.47 points higher** than full unfreezing and **16.65 points higher** than head-only training. Partial unfreezing is a candidate to replicate for field accuracy. The healthy-leaf error remains unresolved. This is one seed, and PlantDoc helped motivate the experiment, so confirm the result across seeds and on a fresh field holdout before selecting a recipe.

Kaggle accepted replication version 1 at commit `3b37279`. The single private job repeats head-only training, the last four blocks and output normalization, and full unfreezing for seeds `2345` and `3456` using the pilot recipe. Together with seed `1234`, these runs will let us compare paired changes in field accuracy, macro-F1, crop accuracy, and healthy-leaf false alarms. [Kaggle replication](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-unfreeze-replication)

### Controlled unfreezing across three seeds

All six replication runs completed in about **4 hours 39 minutes** of job execution. The table combines their results with the pilot. PlantDoc accuracy includes sample standard deviation across seeds on the same field set. [Pilot](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-unfreeze) · [Replication](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-unfreeze-replication)

| Arm | PlantVillage test accuracy | PlantDoc accuracy | PlantDoc macro-F1 | PlantDoc crop accuracy | Healthy assigned a disease |
|---|---:|---:|---:|---:|---:|
| Head only | 92.38% | 41.67% ± 0.18 points | 0.3969 | 70.06% | 34.67% |
| Last four blocks and output norm | 99.09% | 43.70% ± 0.84 points | 0.4142 | 67.74% | 50.61% |
| Full unfreezing | 99.22% | 40.72% ± 0.76 points | 0.3934 | 65.09% | 49.90% |

Partial unfreezing improved PlantDoc accuracy over full unfreezing by **1.75, 4.55, and 2.64 percentage points** across the three seeds, for a mean gain of **2.98 points**. Crop accuracy improved **2.66 points** on average. Healthy-leaf false alarms rose **0.71 points** versus full unfreezing and **15.94 points** versus head-only training. Use partial unfreezing as the baseline for the planned scale and multi-leaf augmentation experiment. PlantDoc informed this choice, so confirm the eventual recipe on a fresh field holdout.

### Scale and multi-leaf augmentation pilot

Kaggle accepted version 1 at commit `49632f2`. One private job compares the last-four-block control with the same recipe plus field-scene augmentation, using seed `1234` and six epochs per arm. Both replace backgrounds with probability **0.50** on training samples with a segmented counterpart. The treatment converts half of those replacements into scenes with a reduced-size leaf. Half of the new scenes attempt to add a second segmented leaf of the same class from the training split. An unavailable second leaf falls back to a single-leaf scene. [Control config](../configs/train/dinov2_s_last4_control.yaml) · [Treatment config](../configs/train/dinov2_s_last4_field_scene.yaml) · [Kaggle job](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-field-scenes)

All **9** targeted dataset tests passed, including deterministic scene rendering and donor label isolation. A config comparison confirmed that the scene probability is the sole training-setting difference. This paired pilot tests the joint effect of scale and multiple leaves. Compare PlantDoc macro-F1, crop accuracy, and healthy-leaf false alarms, then separate the two augmentation effects if the combined recipe warrants further testing.

Both arms completed **3,558 training steps**. Predictions were joined by image path and verified against identical labels for **2,572** PlantDoc images, including **847** healthy leaves. [Kaggle pilot results](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-field-scenes)

| Metric | Control | Scale and multi-leaf scenes |
|---|---:|---:|
| PlantVillage test accuracy | 99.22% | 99.13% |
| PlantDoc accuracy | 42.77% | 44.98% |
| PlantDoc macro-F1 | 0.4014 | 0.4298 |
| PlantDoc crop accuracy | 67.38% | 70.72% |
| Healthy assigned a disease | 51.59% (437 / 847) | 45.10% (382 / 847) |
| PlantDoc accuracy at 50% coverage | 57.39% | 59.64% |

The treatment corrected **116** predictions that the control missed and broke **59** that the control got right, a net gain of **57** images or **2.22 percentage points**. Healthy-leaf false alarms fell **6.49 points**. Replicate the matched comparison before adopting the combined augmentation. This one-seed pilot measures both changes together, and PlantDoc already informed the hypothesis.

On 2026-12-17, private Kaggle replication v1 at `d6aa9c7` completed all four six-epoch DINOv2-S last-four-block runs in about 3 h 9 min. The logs report these paired results on 2,572 PlantDoc images, with control first and combined augmentation second.

| Seed | Accuracy | Macro-F1 |
|---|---:|---:|
| 2345 | 44.40% → 45.57% | 0.4223 → 0.4364 |
| 3456 | 43.93% → 46.35% | 0.4186 → 0.4456 |

Including pilot seed 1234, mean accuracy rose from **43.70% to 45.63%** (+1.93 percentage points) and mean macro-F1 from **0.4141 to 0.4373** using rounded summaries. Both improved on every seed. Advance combined augmentation as the field candidate. The summaries do not establish whether healthy-leaf false alarms fell across seeds. Check predictions before adoption and use a fresh holdout for independent validation because PlantDoc guided development. [Kaggle replication](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-field-scenes-replication)

## 3. Separate calibration, shift detection, and abstention

- **Calibrate on validation and verify calibration after shift.** Temperature scaling reduced MobileNetV3 expected calibration error from **0.147 to 0.0025** on PlantVillage and increased it from **0.26 to 0.57** on PlantDoc. The top half of field predictions by calibrated confidence achieved only **33%** accuracy in that run. Calibration fitted on lab images carries no guarantee for field images. [Calibration results](../README.md)
- **Measure whether an image is unfamiliar and whether a prediction is wrong.** With frozen DINOv2-B features, Mahalanobis distance reached **0.992 AUROC** for lab versus field. A threshold retaining **95%** of lab validation admitted **1.7%** of field images. Within PlantDoc, Mahalanobis reached **0.584 AUROC** for finding wrong answers, while max softmax reached **0.682**. Feature distance is useful as an offline shift signal. The observed coverage makes that threshold a poor default for a field-facing product. The current API uses confidence abstention. The embedding gate remains offline. [Shift experiments](../README.md) · [Serving implementation](../src/plantdx/serve/app.py)

### Healthy-leaf errors across seeds

The [executed prediction report](../report.ipynb) aligns six version-1 pilot and replication JSONL files by unique path and mapped label. Among 847 healthy PlantDoc leaves, the counts assigned any disease changed from 437 to 382, 430 to 408 and 419 to 375 for seeds 1234, 2345 and 3456 respectively. This confirms a reduction for every seed. Augmented checkpoints still raised false alarms on 44.27–48.17% of healthy images. Retain augmentation as the DINOv2-S candidate.

On a fixed uniform sample of 200 of the 2,572 image paths without replacement (random seed 42), paired exact-class accuracy rose from 42.0% to 44.5%, 43.0% to 44.5%, and 41.5% to 45.5%. The sample illustrates the existing benchmark. PlantDoc guided development and includes duplicate images. Two filtered Kaggle output commands bring recorded CLI usage to 13, including one submission.

### Apple field validation submission

On 2026-12-18 Kaggle accepted [private job v1](https://www.kaggle.com/code/vaibhavsingh776/plantdx-apple-field-validation) for the four replication checkpoints (control and augmentation, seeds 2345 and 3456). The [apple CSV](https://www.kaggle.com/datasets/piantic/plantpathology-apple-dataset) contains 1,108 original Train_ rows marked healthy or scab. Exclude added images, Test_ rows, rust and mixed diagnoses. Evaluate full-output accuracy, two-label macro-F1 and healthy error. Submission only, no model decision yet. Overlap is unchecked and this cannot establish generalization across crops.

Kaggle usage through submission on Dec 18 included six CLI operations for this launch (five reads and one push), plus three earlier status/log reads for the previous run. These count commands, not underlying HTTP requests. Remaining quota unknown. No polling after submission.

### Apple field validation results

Kaggle reported v1 complete. The job evaluated all four saved DINOv2-S checkpoints from the field-scene replication on the same 1,108 healthy and scab apple images described above. Predictions used the full classifier output. Macro-F1 averages the two evaluated labels, and healthy error is the share of healthy images assigned any other label.

| Seed | Accuracy control → augmentation | Macro-F1 control → augmentation | Healthy error control → augmentation |
|---|---:|---:|---:|
| 2345 | 74.73% → 74.64% | 0.8050 → 0.7955 | 44.57% → 46.12% |
| 3456 | 76.71% → 78.79% | 0.8321 → 0.8525 | 39.15% → 34.50% |

Mean accuracy across the two seeds rose from 75.72% to 76.71%, with the gain concentrated in seed 3456. Augmentation stays a candidate. Healthy error remains high, the comparison covers two seeds and two apple labels, and overlap with previous datasets remains unchecked. This result does not justify changing the serving default or selecting the best seed on these images.

The status and log checks used two additional read-only Kaggle CLI operations, bringing the recorded total to 11, including one submission. Remaining quota is unknown.

### PlantDoc image audit · 2026-12-18

[Executed notebook](../notebooks/PlantDoc_EDA.ipynb) on the local raw PlantDoc train and test folders with Pillow, SHA-256 and seed 42 for sampling. All 2,572 images decoded across 28 labels and 13 crop tokens. Folder counts ranged from 2 to 191. There were 12 extra byte-identical copies, 11 digest groups spanning splits and 9 spanning labels. These groups may overlap. Both splits are evaluation data. Review conflicting labels before interpreting errors and keep the committed benchmark unchanged. Hashes miss re-encodings and this audit does not check other datasets.

At 256 short-side resize and 224 center crop, estimated median retained area was 57.4% and 12.9% of images retained less than half. Inspect crops for missed symptoms. Area alone cannot measure lesion loss. The notebook executed and validated with five saved figures.

## 4. Verify recoverability before spending GPU time

The Kaggle smoke run completed **30 head-only and 15 full fine-tuning steps** on a T4, then loaded the saved checkpoint for evaluation. The separate resume check sent SIGTERM during full fine-tuning, saved step **36**, and reached step **45** after restart. Model weights, optimizer, scheduler, AMP scaler, and trainer state exactly matched an uninterrupted run under deterministic CUDA settings. The check covers one GPU setup, seed, and interruption. The trainer uses atomic checkpoint replacement and records code, configuration, and data provenance to make recovery auditable. [Smoke and resume records](RESULTS.md#kaggle-cuda-smoke-test) · [Resume check](../scripts/verify_cuda_resume.py)

## 5. Keep FP32 for CPU serving and benchmark before promoting a model

- **Separate training from inference.** Train in PyTorch and serve with FastAPI, NumPy/Pillow preprocessing, and ONNX Runtime. This keeps the Docker runtime independent of torch. CI checks that torch-free import, and export checks logit parity before using the graph. Readiness, Prometheus metrics, and the model hash support rollout checks and traceability. [Serving design](DESIGN.md) · [CI](../.github/workflows/ci.yml)
- **FP32 over INT8 for the current MobileNetV3.** Static per-channel INT8 cut size from **16.5 to 4.5 MB** and was **1.7–2× faster** per CPU batch. It cost **2.2 points** on PlantVillage and **5.1 points** on PlantDoc. FP32 ONNX matched PyTorch to about **4 × 10⁻⁶** in the export check and remains the default. INT8 is available as an explicit opt-in. [Export benchmark](../README.md) · [Serving default](../src/plantdx/serve/app.py)
- **Optimize JPEG decode and use worker processes.** With the MobileNetV3 service on an Apple M5, draft JPEG decoding moved single-worker throughput from **~70 to ~97 requests/s**, with **98.2%** prediction agreement and a **0.12-point** accuracy drop. Four workers reached **≥124 requests/s** and **~220 ms p50** at 32 concurrent requests. The load client ran on the same machine and limited the measurement. Dynamic batching gave no gain and worsened performance at 64 concurrent requests in this CPU test. Batching stays disabled by default, and a bounded queue returns **503** under overload. [Serving benchmarks](../README.md) · [Request path and operational design](DESIGN.md#3-request-path-and-where-the-time-goes)

### DINOv2 CPU benchmark

Apple M5, ONNX Runtime **1.32.0**, FP32 CPU provider, batch **1**, **224 × 224** synthetic inputs, **20** warmup calls and **200** timed calls per model and thread count. Timings exclude image decoding, HTTP, and queueing. DINOv2-S used the actual Kaggle checkpoint from seed **3456**, selected by PlantVillage validation macro-F1 (**0.9932**). DINOv2-B used the pretrained backbone with a 38-output linear head as a latency proxy. The historical **45.2%** field score comes from the separately trained frozen probe.

| Model | ONNX size | 2 threads p50 / p95 / p99 | 4 threads p50 / p95 / p99 | Max ONNX vs. PyTorch logit error |
|---|---:|---:|---:|---:|
| Fine-tuned DINOv2-S | 83.4 MiB | 25.58 / 27.49 / 31.32 ms | 15.16 / 17.13 / 20.15 ms | 5.48 × 10⁻⁶ |
| DINOv2-B latency proxy | 328.0 MiB | 69.22 / 70.36 / 71.44 ms | 48.48 / 50.85 / 55.79 ms | 2.36 × 10⁻⁵ |

**Decision.** Advance DINOv2-S to a FastAPI load test. At four threads, DINOv2-S had about **31% of DINOv2-B's median model latency** and **one-quarter of its ONNX file size**. DINOv2-B retains the best historical field accuracy at **45.2%** from one probe run. [Kaggle checkpoint provenance](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-comparison)

### FastAPI load test

On 2026-12-15, serving code at `bdfce5e` compared the existing FP32 MobileNetV3 background-replacement export with the FP32 DINOv2-S seed 3456 checkpoint. Each model used the same Apple M5, four Uvicorn workers, two ONNX Runtime threads per worker, batch one, JPEG draft decode, and the same 200 PlantDoc JPEGs (median 0.46 MP, max 12.17 MP). The loopback client made multipart requests for 15 seconds per setting using the repo's closed-loop load generator. The timing includes upload, preprocessing, queueing, inference, and the response. [Load generator](../scripts/loadtest.py)

| Concurrent clients | MobileNetV3 successful req/s | MobileNetV3 p50 / p99 | DINOv2-S successful req/s | DINOv2-S p50 / p99 |
|---:|---:|---:|---:|---:|
| 1 | 123.0 | 7.2 / 21.6 ms | 33.7 | 29.6 / 44.9 ms |
| 8 | 360.0 | 21.0 / 54.9 ms | 83.7 | 108.5 / 163.9 ms |
| 32 | 320.7 | 99.7 / 632.8 ms | 81.9 | 401.0 / 569.9 ms |

All **15,122** requests succeeded across the six cases. This was one short pass per setting, with the client and server sharing the CPU. With a closed-loop client, equal concurrency can produce different request rates. The lower DINOv2-S p99 at concurrency 32 was observed while it served about one-quarter as many requests. Zero observed 503s only describes this load test.

**Decision.** Keep MobileNetV3 as the default and retain DINOv2-S as the higher-accuracy candidate. In the earlier full PlantDoc evaluations, the exact DINOv2-S checkpoint reached **41.29%** versus **24.9%** for the MobileNetV3 recipe. At concurrency 8, DINOv2-S delivered **83.7 req/s** versus **360.0 req/s**, with **163.9 ms** versus **54.9 ms** p99. Before promotion, measure accuracy at the intended coverage and check sustained p99 and 503 rates at equal offered load from a separate client. [Accuracy provenance](RESULTS.md) · [DINOv2-S run](https://www.kaggle.com/code/vaibhavsingh776/plantdx-dinov2-s-comparison)

### Equal-rate load and live abstention

The follow-up used the same models, 200 JPEG payloads, and four-worker CPU configuration. A loopback client scheduled arrivals independently of responses for 20 seconds at each offered rate. The client capped in-flight requests at 128 and counted dropped arrivals. p99 measures successful responses from their scheduled arrival time, including queueing. Each setting ran once on the same host as the service.

| Offered req/s | MobileNetV3 p99 | MobileNetV3 completed | DINOv2-S p99 | DINOv2-S completed |
|---:|---:|---:|---:|---:|
| 40 | 38 ms | 800 / 800 | 186 ms | 800 / 800 |
| 70 | 64 ms | 1,400 / 1,400 | 403 ms | 1,400 / 1,400 |
| 100 | 38 ms | 2,000 / 2,000 | 4,724 ms | 1,536 / 2,000 |

The client dropped the other **464 arrivals (23.2%)** at 100 req/s for DINOv2-S. Neither server returned a 503. The client cap and the server's 512-entry queue limit what this tells us about server load shedding.

With both APIs abstaining below **0.60** calibrated confidence, the live evaluation sent all **2,572 PlantDoc images** using the folder-to-class mapping. Each API returned one HTTP 413 for an oversized image. Coverage uses all submitted images as the denominator, and accepted accuracy uses only predictions that cleared the threshold.

| Model | Coverage | Accuracy when answering |
|---|---:|---:|
| MobileNetV3 FP32 | 80.56% (2,072 / 2,572) | 27.32% (566 / 2,072) |
| DINOv2-S FP32 | 74.11% (1,906 / 2,572) | 48.79% (930 / 1,906) |

**Decision.** Keep MobileNetV3 as the CPU default at the tested resource budget. DINOv2-S improved accepted accuracy by **21.47 percentage points** at **6.45 points** lower coverage. Its loopback p99 reached **403 ms** at 70 req/s and it fell behind at 100 req/s. Check the candidate from a separate host under sustained load before setting any deployment rate or latency target. [Label mapping](../configs/plantdoc_to_plantvillage.json)

The shared load client now supports fixed offered rates and reports client-side drops separately from HTTP responses. A mock transport check accounted for all 10 scheduled requests as two successes and eight client drops under a one-request cap. The separate-host benchmark is pending an available load generator. [Load client](../scripts/loadtest.py)

### Sustained local follow-up

With no separate load-generator host available, repeated the comparison over loopback for **60 seconds per case**, using the same 200 JPEGs, four workers, two ONNX Runtime threads per worker, and a client cap of 128 in-flight requests. Each case ran once. p99 is measured from each request's scheduled arrival and includes time spent waiting in the load client.

| Offered req/s | MobileNetV3 completed | MobileNetV3 p99 | DINOv2-S completed | DINOv2-S p99 |
|---:|---:|---:|---:|---:|
| 70 | 4,199 / 4,200 | 1.11 s | 4,200 / 4,200 | 1.99 s |
| 100 | 5,997 / 6,000 | 8.50 s | 4,799 / 6,000 | 3.21 s |

MobileNetV3 had **four client read errors** across its two settings. At 100 req/s, DINOv2-S had **1,201 client drops (20.02%)** and completed its remaining requests in **62.01 s**, for **77.4 successful req/s** including drain time. Neither model returned a 503. The 20-second pilot measured MobileNetV3 p99 at **38 ms** at 100 req/s. The large swing in this shared-host run leaves tail latency inconclusive. At 100 req/s, the p99 comparison also reflects different numbers of completed requests. Keep MobileNetV3 as the default. An instrumented repeat could separate load-client scheduling delay from application request time before drawing conclusions about server latency.

### Leaf upload frontend · 2026-12-18

Serve [the responsive page](../src/plantdx/serve/index.html) from FastAPI at `/` using the existing model and prediction endpoints. This keeps inference on the same origin without a separate frontend build. Hide guesses on abstention and show the API retake message.

On the local working tree based on `01fb7ed`, `uv run pytest -q tests/test_serving.py` passed all 14 tests. A temporary Playwright check used headless Chrome and local Uvicorn with the three-class ONNX fixture from that test file. A green PNG produced three confidence bars, a black PNG produced the retake view with zero bars, and a corrupt PNG disabled submission. Both result states fit a 375 px viewport without horizontal overflow. This verifies browser integration only. No trained export was configured for this check. The serving model decision is unchanged.

## Interview opener

> I started with a 97% lab classifier and built an evaluation that exposed how poorly lab accuracy predicted field performance. On the same field benchmark, frozen DINOv2 features gave a much larger gain than fine-tuning DINOv2-S. I then tested confidence under shift and measured serving cost so I could explain both when the model should answer and which model was practical to run.

### Trained model browser smoke test

On 2026-12-18, headless Chrome uploaded a local PlantDoc Apple Scab Leaf photo through the frontend on Uvicorn loopback at code commit `1061da9`. The MobileNetV3 background-augmentation FP32 export from run `20261211-022722_mnv3_bgaug` (SHA-256 prefix `420653d21065`) returned HTTP 200 and predicted apple scab at 99.78% model confidence. The browser showed the result and three ranked scores. This single previously available evaluation image verifies the live upload path. It cannot establish accuracy or calibration. The serving default decision is unchanged.
