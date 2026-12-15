"""Compare interrupted and uninterrupted DINOv2-S training on CUDA."""

import argparse
import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import torch

TOTAL_STEPS = 45
INTERRUPT_STEP = 35
TRAIN = (
    "import torch; "
    "torch.use_deterministic_algorithms(True); "
    "from plantdx.train import main; main()"
)


def run_training(args: list[str], *, interrupt: bool = False) -> None:
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    command = [sys.executable, "-u", "-c", TRAIN, *args]
    sent_signal = False
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if interrupt and not sent_signal and f"INFO step={INTERRUPT_STEP} epoch=1 " in line:
                proc.send_signal(signal.SIGTERM)
                sent_signal = True
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    if interrupt and not sent_signal:
        raise RuntimeError("Run never reached the requested interruption point")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Resume verification requires CUDA")

    tag = f"debug_cuda_resume_{args.seed}_{uuid.uuid4().hex[:8]}"
    overrides = [
        f"seed={args.seed}",
        f"train.max_steps={TOTAL_STEPS}",
        "train.epochs=2",
        "data.max_train_samples=1920",
        "data.max_eval_samples=512",
        "train.log_every=5",
        "train.warmup_steps=5",
    ]
    root = Path("runs/debug")
    for suffix in ("interrupted", "reference"):
        name = f"{tag}_{suffix}"
        command = ["--config", args.config]
        for override in [*overrides, f"run_name={name}"]:
            command.extend(("--set", override))
        interrupt = suffix == "interrupted"
        run_training(command, interrupt=interrupt)
        (run,) = root.glob(f"*_{name}")
        if interrupt:
            interrupted_run = run
            checkpoint = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
            saved_step = checkpoint["state"]["step"]
            del checkpoint
            if not INTERRUPT_STEP <= saved_step < TOTAL_STEPS or (run / "DONE").exists():
                raise RuntimeError(f"Unexpected interrupted run state at step {saved_step}")
            run_training(["--resume", str(run)])
        else:
            reference_run = run

    for run in (interrupted_run, reference_run):
        if json.loads((run / "DONE").read_text())["step"] != TOTAL_STEPS:
            raise RuntimeError(f"Incomplete run: {run}")
    resumed = torch.load(interrupted_run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
    reference = torch.load(reference_run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "scheduler", "scaler", "state"):
        torch.testing.assert_close(resumed[key], reference[key], rtol=0, atol=0)
    print(f"CUDA_RESUME_PASS resumed_from={saved_step} final_step={TOTAL_STEPS}", flush=True)


if __name__ == "__main__":
    main()
