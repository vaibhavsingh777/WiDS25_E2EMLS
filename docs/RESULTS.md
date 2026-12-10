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

Manifests: `data/manifests/plantvillage_v2.csv` and `plantdoc_v2.csv` (committed; built at the commit in
`build_commit_v2.txt`). Both evals used identical manifest hashes (checked by `scripts/compare_evals.py`).
