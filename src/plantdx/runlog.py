"""Run directories: every training/eval job explains itself.

A run dir holds git state, the exact command, resolved config, data fingerprints,
dependency snapshot, environment info, a log file and append-only metrics.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def git_state() -> dict[str, str]:
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "remote": _git("config", "--get", "remote.origin.url"),
        "status": _git("status", "--porcelain"),
    }


def code_is_dirty() -> bool:
    """True if tracked code/config/scripts have uncommitted changes."""
    status = _git("status", "--porcelain", "--", "src", "configs", "scripts", "pyproject.toml", "uv.lock")
    return bool(status)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_fingerprint(path: Path, split: str | None = None, count_rows: bool = True) -> dict[str, Any]:
    path = Path(path)
    st = path.stat()
    fp: dict[str, Any] = {
        "path": str(path),
        "abs_path": str(path.resolve()),
        "sha256": sha256_file(path),
        "bytes": st.st_size,
        "mtime": st.st_mtime,
    }
    if split:
        fp["split"] = split
    if count_rows and path.suffix in {".csv", ".jsonl"}:
        with open(path) as f:
            n = sum(1 for _ in f)
        fp["rows"] = n - 1 if path.suffix == ".csv" else n
    return fp


class RunDir:
    """Creates and populates runs/<timestamp>_<name>/ (or runs/debug/... for debug runs)."""

    def __init__(self, name: str, root: Path | None = None, resume_dir: Path | None = None):
        root = Path(root) if root else REPO_ROOT / "runs"
        self.debug = name.startswith("debug_")
        if resume_dir is not None:
            self.path = Path(resume_dir)
            if not self.path.is_dir():
                raise FileNotFoundError(f"resume dir {self.path} does not exist")
            self.resumed = True
        else:
            base = root / "debug" if self.debug else root
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.path = base / f"{stamp}_{name}"
            self.path.mkdir(parents=True, exist_ok=False)
            self.resumed = False
        (self.path / "checkpoints").mkdir(exist_ok=True)
        self.logger = self._setup_logger()
        self._metrics = open(self.path / "metrics.jsonl", "a", buffering=1)

    # --- setup -----------------------------------------------------------------
    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"plantdx.run.{self.path.name}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh = logging.FileHandler(self.path / "train.log", mode="a")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.handlers[:] = [fh, sh]
        return logger

    def enforce_clean_code(self) -> None:
        if code_is_dirty() and not self.debug:
            raise RuntimeError(
                "Uncommitted changes in src/configs/scripts. Commit before a real run, "
                "or prefix the run name with 'debug_' for a short debug run."
            )

    def write_provenance(self, config: dict[str, Any], data_inputs: dict[str, dict[str, Any]],
                         launcher: Path | None = None) -> dict[str, str]:
        suffix = ".resume" if self.resumed else ""
        g = git_state()
        (self.path / f"git{suffix}.txt").write_text(
            "\n".join(f"{k}: {v}" for k, v in g.items() if k != "status")
            + f"\nstatus:\n{g['status'] or '(clean)'}\n"
        )
        if g["status"]:
            (self.path / f"git{suffix}.diff").write_text(_git("diff", "HEAD"))
        (self.path / f"command{suffix}.txt").write_text(
            f"cwd: {os.getcwd()}\nargv: {' '.join(sys.argv)}\n"
            + "".join(f"{k}={'<set>' if 'KEY' in k or 'TOKEN' in k else v}\n"
                      for k, v in os.environ.items()
                      if k.startswith(("PYTORCH_", "OMP_", "WANDB_", "CUDA_")))
        )
        if not self.resumed:
            (self.path / "config.json").write_text(json.dumps(config, indent=2, default=str))
            (self.path / "data.json").write_text(json.dumps(data_inputs, indent=2))
            data_copy = self.path / "data"
            data_copy.mkdir(exist_ok=True)
            for entry in data_inputs.values():
                p = Path(entry["abs_path"])
                if p.exists() and p.stat().st_size < 10 * 1024 * 1024:
                    shutil.copy2(p, data_copy / p.name)
        deps = self.path / "deps"
        deps.mkdir(exist_ok=True)
        for f in ("pyproject.toml", "uv.lock"):
            if (REPO_ROOT / f).exists():
                shutil.copy2(REPO_ROOT / f, deps / f)
        freeze = subprocess.run(["uv", "pip", "freeze"], cwd=REPO_ROOT, capture_output=True, text=True)
        (deps / "freeze.txt").write_text(freeze.stdout)
        if launcher is not None and Path(launcher).exists():
            (self.path / "launch").mkdir(exist_ok=True)
            shutil.copy2(launcher, self.path / "launch" / Path(launcher).name)
        (self.path / "env.txt").write_text(env_info())
        return g

    def check_data_unchanged(self, data_inputs: dict[str, dict[str, Any]]) -> None:
        saved = json.loads((self.path / "data.json").read_text())
        for key, entry in saved.items():
            if key not in data_inputs or data_inputs[key]["sha256"] != entry["sha256"]:
                raise RuntimeError(f"Data input '{key}' changed since this run started; refusing to resume.")

    # --- logging ---------------------------------------------------------------
    def log_metrics(self, **metrics: Any) -> None:
        metrics.setdefault("time", time.time())
        self._metrics.write(json.dumps(metrics, default=float) + "\n")
        self._metrics.flush()

    def append_jsonl(self, filename: str, rows: list[dict[str, Any]]) -> None:
        with open(self.path / filename, "a") as f:
            for r in rows:
                f.write(json.dumps(r, default=float) + "\n")
            f.flush()

    def close(self) -> None:
        self._metrics.close()
        for h in self.logger.handlers:
            h.flush()


def env_info() -> str:
    import torch

    lines = [
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
        f"machine: {platform.machine()}",
        f"torch: {torch.__version__}",
        f"cuda_available: {torch.cuda.is_available()}",
        f"mps_available: {torch.backends.mps.is_available()}",
    ]
    if torch.cuda.is_available():
        lines += [f"cuda: {torch.version.cuda}", f"gpu: {torch.cuda.get_device_name(0)}"]
    return "\n".join(lines) + "\n"
