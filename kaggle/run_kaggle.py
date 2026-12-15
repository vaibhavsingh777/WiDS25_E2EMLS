"""Kaggle GPU runner. Pushed as a *private* script kernel by scripts/kaggle_push.sh, which fills in
the placeholders below. It runs the exact committed code from GitHub, never a local copy:

1. clone the repo at COMMIT and verify the hash
2. download PlantVillage + PlantDoc at the pinned commits (scripts/download_data.sh)
3. uv sync --locked with the CUDA torch group
4. train each config, then evaluate its best checkpoint on PV test + PlantDoc

Run dirs (with git.txt, data.json, logs, metrics, checkpoints) land in /kaggle/working/runs,
which becomes the kernel output (`kaggle kernels output <id>`).
"""

import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

REPO = "__REPO__"
COMMIT = "__COMMIT__"
CONFIGS = "__CONFIGS__".split()
MODE = "__MODE__"  # "smoke", "resume", "full", "compare", or "unfreeze"
SEEDS = "__SEEDS__".split()
DINO_SMALL_CONFIG = "configs/train/dinov2_s_lpft.yaml"
DINO_SMALL_BACKBONE = "vit_small_patch14_dinov2.lvd142m"
SPLITS = ("test", "plantdoc")
METRICS = ("accuracy", "macro_f1", "acc@cov50")
UNFREEZE_ARMS = (("head", 0), ("last4", 4), ("full", -1))

SRC = Path("/tmp/plantdx")
OUT = Path("/kaggle/working")


def sh(cmd: str, cwd: Path | None = None, *, stream: bool = False) -> str:
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.run(
        cmd, shell=True, cwd=cwd, text=True, stdout=None if stream else subprocess.PIPE, stderr=subprocess.STDOUT
    )
    output = p.stdout or ""
    if output:
        print(output[-20000:], flush=True)
    print(f"[exit {p.returncode} after {time.time() - t0:.0f}s]", flush=True)
    if p.returncode != 0:
        sys.exit(f"command failed: {cmd}")
    return output


def comparison_row(seed: str, frozen: Path, lpft: Path) -> dict:
    row = {"seed": int(seed)}
    for arm, run in (("frozen", frozen), ("lpft", lpft)):
        summary = json.loads((run / "summary.json").read_text())
        row[arm] = {"run": run.name}
        for split in SPLITS:
            row[arm][split] = {key: summary[split][key] for key in ("n", *METRICS)}
    for split in SPLITS:
        if row["frozen"][split]["n"] != row["lpft"][split]["n"]:
            raise RuntimeError(f"Evaluation sample counts differ for seed {seed}, split {split}")
    return row


def write_comparison(rows: list[dict]) -> None:
    aggregate = {}
    for arm in ("frozen", "lpft"):
        aggregate[arm] = {}
        for split in SPLITS:
            aggregate[arm][split] = {}
            for metric in METRICS:
                values = [row[arm][split][metric] for row in rows]
                aggregate[arm][split][metric] = {
                    "mean": statistics.mean(values),
                    "sample_sd": statistics.stdev(values),
                }
    summary = {"commit": COMMIT, "per_seed": rows, "aggregate": aggregate}
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("COMPARISON " + json.dumps(summary), flush=True)


def unfreeze_row(arm: str, seed: str, run: Path) -> dict:
    summary = json.loads((run / "summary.json").read_text())
    with (run / "predictions_plantdoc.jsonl").open() as handle:
        rows = [json.loads(line) for line in handle]
    healthy = [row for row in rows if row["label"].endswith("___healthy")]
    return {
        "arm": arm,
        "seed": int(seed),
        "run": run.name,
        "test_accuracy": summary["test"]["accuracy"],
        "plantdoc_accuracy": summary["plantdoc"]["accuracy"],
        "plantdoc_macro_f1": summary["plantdoc"]["macro_f1"],
        "plantdoc_crop_accuracy": sum(
            row["pred"].partition("___")[0] == row["label"].partition("___")[0] for row in rows
        )
        / len(rows),
        "plantdoc_healthy_to_disease": sum(not row["pred"].endswith("___healthy") for row in healthy) / len(healthy),
    }


def main() -> None:
    if MODE == "compare" and (CONFIGS != [DINO_SMALL_CONFIG] or len(SEEDS) != 3 or len(set(SEEDS)) != 3):
        sys.exit("compare mode requires the DINOv2-S LP-FT config and three distinct seeds")
    if MODE == "unfreeze" and (CONFIGS != [DINO_SMALL_CONFIG] or not SEEDS):
        sys.exit("unfreeze mode requires the shared DINOv2-S LP-FT config and at least one seed")

    sh("nvidia-smi")
    sh("curl -LsSf https://astral.sh/uv/install.sh | sh")
    uv_path = shutil.which("uv") or shutil.which(str(Path.home() / ".local/bin/uv"))
    if uv_path is None:
        sys.exit("uv installer completed, but no executable was found")
    uv = shlex.quote(uv_path)
    uv_run = f"{uv} run --no-sync"  # Reuse the environment synced with the CUDA dependency group.
    sh(f"git clone --filter=blob:none {REPO} {SRC}")
    sh(f"git checkout --quiet {COMMIT}", cwd=SRC)
    head = sh("git rev-parse HEAD", cwd=SRC).strip()
    assert head == COMMIT, f"checked out {head}, expected {COMMIT}"
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    os.symlink(OUT / "runs", SRC / "runs")  # run dirs go straight to the kernel output
    sh("./scripts/download_data.sh", cwd=SRC)
    sh(f"{uv} sync --locked --no-group torch-cpu --group torch-cuda", cwd=SRC)
    sh(
        f"{uv_run} python -c \"import torch; assert torch.cuda.is_available(), 'no CUDA'; "
        f'print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"',
        cwd=SRC,
    )

    comparison = []
    unfreeze_results = []
    arms = UNFREEZE_ARMS if MODE == "unfreeze" else (("", -1),)
    for cfg, (arm, blocks) in product(CONFIGS, arms):
        for seed in SEEDS:
            if MODE == "resume":
                sh(f"{uv_run} python scripts/verify_cuda_resume.py {shlex.quote(cfg)} {shlex.quote(seed)}", cwd=SRC)
                continue
            name = Path(cfg).stem + f"_s{seed}"
            sets = [f"seed={seed}"]
            if MODE == "unfreeze":
                name += f"_{arm}"
                sets.append(f"train.lp_unfreeze_blocks={blocks}")
            if MODE == "smoke":
                name = f"debug_kaggle_{name}"
                sets += [
                    "train.max_steps=45",  # 30 head-only steps (epoch 0) + 15 full fine-tuning
                    "train.epochs=2",
                    "data.max_train_samples=1920",
                    "data.max_eval_samples=512",
                    "train.log_every=5",
                    "train.warmup_steps=5",
                ]
            sets.append(f"run_name={name}")
            args = " ".join(f"--set {s}" for s in sets)
            root = SRC / "runs" / ("debug" if MODE == "smoke" else "")
            if MODE == "compare":
                pattern = "*_probe_vit_small_patch14_dinov2"
                prior = set(root.glob(pattern))
                sh(
                    f"{uv_run} python -m plantdx.probe --backbone {DINO_SMALL_BACKBONE} "
                    f"--seed {shlex.quote(seed)} --num-workers 4",
                    cwd=SRC,
                    stream=True,
                )
                (frozen,) = set(root.glob(pattern)) - prior
            sh(
                f"{uv_run} python -m plantdx.train --config {cfg} {args}",
                cwd=SRC,
                stream=MODE in {"compare", "unfreeze"},
            )
            run = sorted(root.glob(f"*_{name}"))[-1]
            ev = "--max-samples 512" if MODE == "smoke" else ""
            eval_name = f"eval_{run.name}"
            if MODE in {"compare", "unfreeze"}:
                ev = f"--num-workers 4 --name {eval_name}"
            sh(
                f"{uv_run} python -m plantdx.evaluate --checkpoint {run}/checkpoints/best.pt {ev}",
                cwd=SRC,
                stream=MODE in {"compare", "unfreeze"},
            )
            if MODE == "compare":
                (lpft,) = root.glob(f"*_{eval_name}")
                row = comparison_row(seed, frozen, lpft)
                comparison.append(row)
                print("COMPARISON_SEED " + json.dumps(row), flush=True)
            if MODE == "unfreeze":
                (evaluated,) = root.glob(f"*_{eval_name}")
                row = unfreeze_row(arm, seed, evaluated)
                unfreeze_results.append(row)
                print("UNFREEZE_ARM " + json.dumps(row), flush=True)
    if MODE == "compare":
        write_comparison(comparison)
    if MODE == "unfreeze":
        (OUT / "unfreezing.json").write_text(json.dumps({"commit": COMMIT, "arms": unfreeze_results}, indent=2) + "\n")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
