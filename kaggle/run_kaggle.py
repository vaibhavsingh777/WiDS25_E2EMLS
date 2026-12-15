"""Kaggle GPU runner. Pushed as a *private* script kernel by scripts/kaggle_push.sh, which fills in
the placeholders below. It runs the exact committed code from GitHub, never a local copy:

1. clone the repo at COMMIT and verify the hash
2. download PlantVillage + PlantDoc at the pinned commits (scripts/download_data.sh)
3. uv sync --locked with the CUDA torch group
4. train each config, then evaluate its best checkpoint on PV test + PlantDoc

Run dirs (with git.txt, data.json, logs, metrics, checkpoints) land in /kaggle/working/runs,
which becomes the kernel output (`kaggle kernels output <id>`).
"""

import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = "__REPO__"
COMMIT = "__COMMIT__"
CONFIGS = "__CONFIGS__".split()
MODE = "__MODE__"  # "smoke", "resume", or "full"
SEEDS = "__SEEDS__".split()

SRC = Path("/tmp/plantdx")
OUT = Path("/kaggle/working")


def sh(cmd: str, cwd: Path | None = None) -> str:
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout[-20000:], flush=True)
    print(f"[exit {p.returncode} after {time.time() - t0:.0f}s]", flush=True)
    if p.returncode != 0:
        sys.exit(f"command failed: {cmd}")
    return p.stdout


def main() -> None:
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

    for cfg in CONFIGS:
        for seed in SEEDS:
            if MODE == "resume":
                sh(f"{uv_run} python scripts/verify_cuda_resume.py {shlex.quote(cfg)} {shlex.quote(seed)}", cwd=SRC)
                continue
            name = Path(cfg).stem + f"_s{seed}"
            sets = [f"seed={seed}"]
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
            sh(f"{uv_run} python -m plantdx.train --config {cfg} {args}", cwd=SRC)
            root = SRC / "runs" / ("debug" if MODE == "smoke" else "")
            run = sorted(root.glob(f"*_{name}"))[-1]
            ev = "--max-samples 512" if MODE == "smoke" else ""
            sh(f"{uv_run} python -m plantdx.evaluate --checkpoint {run}/checkpoints/best.pt {ev}", cwd=SRC)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
