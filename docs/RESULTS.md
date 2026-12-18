# Result provenance

Every number in the README comes from one of these run directories (under `runs/`, not committed).
Each holds `git.txt` (commit), `config.json`, `data.json` (sha256 of every manifest), logs and metrics.

| Result | Run directory | Commit |
|---|---|---|
| Baseline training | `20261211-012929_mnv3_baseline` | b979710 |
| Background-replacement training | `20261211-022722_mnv3_bgaug` | 340eadc |
| Baseline eval (PV test + PlantDoc) | `20261211-022729_eval_20261211-012929_mnv3_baseline` | 340eadc |
| Bgaug eval | `20261211-032159_eval_20261211-022722_mnv3_bgaug` | c58a044 |
| ONNX/INT8 export, accuracy, CPU latency | `20261211-032540_export_20261211-022722_mnv3_bgaug` | 86c760d |
| Serving matrix, full decode, 1 worker | `20261211-032940_bench_serving` | 86c760d |
| Serving, draft decode, 1 vs 4 workers | `20261211-033625_bench_serving_w1`, `20261211-033802_bench_serving_w4` | see git.txt |
| Load-generator bottleneck check | `20261211-033955_bench_client_check` | see git.txt |
| Linear probe, MobileNetV3-L | `20261211-120134_probe_mobilenetv3_large_100` | 99a0aad |
| Linear probe, DINOv2 ViT-S/14 | `20261211-120533_probe_vit_small_patch14_dinov2` | 99a0aad |
| Linear probe, CLIP ViT-B/16 | `20261211-121608_probe_vit_base_patch16_clip_224` | 99a0aad |
| Linear probe, DINOv2 ViT-B/14 | `20261211-124034_probe_vit_base_patch14_dinov2` | 99a0aad |
| Shift detection, MobileNetV3-L features | `20261211-132452_ood_20261211-120134_probe_mobilenetv3_large_100` | ac17ac6 |
| Shift detection, DINOv2 ViT-S/14 features | `20261211-134626_ood_20261211-120533_probe_vit_small_patch14_dinov2` | ac17ac6 |
| Shift detection, CLIP ViT-B/16 features | `20261211-134849_ood_20261211-121608_probe_vit_base_patch16_clip_224` | ac17ac6 |
| Shift detection, DINOv2 ViT-B/14 features | `20261211-135754_ood_20261211-124034_probe_vit_base_patch14_dinov2` | ac17ac6 |

Manifests: `data/manifests/plantvillage_v2.csv` and `plantdoc_v2.csv` (committed; built at the commit in
`build_commit_v2.txt`). Both evals used identical manifest hashes (checked by `scripts/compare_evals.py`).

All four probe runs read the same PlantDoc manifest (sha256 a5776912f7e8…) and PlantVillage manifest.

## Kaggle CUDA smoke test

On 2026-12-15, version 2 of the private Kaggle job ran DINOv2-S LP-FT on a Tesla T4 at commit `9985cd9` with seed `1234`. It completed 30 head-only steps and 15 full fine-tuning steps, saved a checkpoint, and evaluated it. [Kaggle job](https://www.kaggle.com/code/vaibhavsingh776/plantdx-smoke-931c64c)

| Split | Images | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| PlantVillage test | 512 | 49.02% | 0.2856 |
| PlantDoc | 512 | 17.19% | 0.1509 |

Training was capped at 1,920 images and 45 steps. These subset scores verify the CUDA workflow. The completed [three-seed comparison and CPU benchmark](DECISIONS.md) use separate runs.

### CUDA checkpoint resume

On 2026-12-15, the private Kaggle resume job at commit `6fce26f` used the same DINOv2-S config and seed with deterministic CUDA operations enabled. SIGTERM saved a checkpoint at step 36 during full fine-tuning. At step 45, the resumed and uninterrupted checkpoints matched exactly for model weights, optimizer, scheduler, AMP scaler, and trainer state. Both runs reached a best validation macro-F1 of 0.3033. [Kaggle resume job](https://www.kaggle.com/code/vaibhavsingh776/plantdx-cuda-resume)
app