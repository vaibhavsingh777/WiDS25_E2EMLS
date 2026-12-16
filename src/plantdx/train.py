"""Resumable training loop.

    uv run python -m plantdx.train --config configs/train/baseline.yaml
    uv run python -m plantdx.train --resume runs/<dir>          # continue a killed run

Full state (model, optimizer, scheduler, scaler, epoch, step, batch-in-epoch, best
metric, RNG states) is saved atomically every N steps / M minutes and on SIGTERM/SIGINT.
Each epoch's order is a permutation seeded by seed+epoch, so a resumed run skips the
batches it already consumed and sees the same data order.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import time
from collections import Counter
from pathlib import Path

import numpy as np
import timm
import timm.optim
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from plantdx.config import Config, load_config
from plantdx.data.dataset import ManifestDataset, eval_transform, read_manifest, seed_worker, train_transform
from plantdx.metrics import classification_report
from plantdx.models import build_model, count_params, data_config, set_backbone_trainable
from plantdx.runlog import RunDir, file_fingerprint


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        st["mps"] = torch.mps.get_rng_state()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda"]])
    if "mps" in st and torch.backends.mps.is_available():
        torch.mps.set_rng_state(st["mps"].cpu())


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def subsample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Class-stratified deterministic subset (debug runs / quick evals)."""
    if not n or n >= len(rows):
        return rows
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in idx]


def autocast_ctx(device: torch.device, amp: str):
    if amp == "none":
        return torch.autocast(device.type, enabled=False)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device.type, dtype=dtype)


def device_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 2**20
    return 0.0


@torch.no_grad()
def evaluate(model, loader, device, amp, num_classes) -> tuple[dict, float]:
    model.eval()
    ys, preds, nll, n = [], [], 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with autocast_ctx(device, amp):
            logits = model(x)
        logits = logits.float()
        nll += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        ys.append(y.cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
    rep = classification_report(np.concatenate(ys), np.concatenate(preds), num_classes)
    model.train()
    return rep, nll / max(n, 1)


def make_lr_lambda(warmup: int, total: int, lp_steps: int = 0, lp_mult: float = 1.0):
    """Warmup + cosine. With LP-FT, the head-only phase (first lp_steps) and the full fine-tuning
    phase each get their own warmup + cosine; the head-only phase is scaled by lp_mult."""

    def cosine(step: int, length: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, length - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    def f(step: int) -> float:
        if step < lp_steps:
            return lp_mult * cosine(step, lp_steps)
        return cosine(step - lp_steps, total - lp_steps)

    return f


def train(cfg: Config, resume_dir: Path | None = None, launcher: Path | None = None) -> Path:
    if cfg.train.lp_unfreeze_blocks != -1 and (cfg.train.lp_epochs <= 0 or cfg.model.freeze_backbone):
        raise ValueError("lp_unfreeze_blocks requires lp_epochs > 0 and freeze_backbone=false")
    stop = {"flag": False, "signal": None}

    def handler(signum, _frame):
        stop["flag"], stop["signal"] = True, signal.Signals(signum).name

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)

    run = RunDir(cfg.run_name, resume_dir=resume_dir)
    run.enforce_clean_code()
    log = run.logger
    data_inputs = {
        "manifest": file_fingerprint(Path(cfg.data.manifest), split="train/val/test"),
        "classes": file_fingerprint(Path(cfg.data.classes)),
    }
    if run.resumed:
        run.check_data_unchanged(data_inputs)
    g = run.write_provenance(cfg.to_dict(), data_inputs, launcher=launcher)
    seed_everything(cfg.seed)
    device = pick_device()

    classes = json.loads(Path(cfg.data.classes).read_text())
    num_classes = len(classes)
    all_rows = read_manifest(Path(cfg.data.manifest))
    train_rows = subsample([r for r in all_rows if r["split"] == "train"], cfg.data.max_train_samples, cfg.seed)
    val_rows = subsample([r for r in all_rows if r["split"] == "val"], cfg.data.max_eval_samples, cfg.seed)

    model = build_model(
        cfg.model.name,
        num_classes,
        cfg.model.pretrained,
        cfg.model.freeze_backbone,
        cfg.model.drop_rate,
        cfg.model.img_size,
        cfg.model.drop_path_rate,
    ).to(device)
    dc = data_config(model)
    train_ds = ManifestDataset(
        train_rows,
        Path(cfg.data.raw_root),
        train_transform(cfg.model.img_size, dc["mean"], dc["std"]),
        bg_replace_p=cfg.train.bg_replace_p,
        seed=cfg.seed,
        field_scene_p=cfg.train.field_scene_p,
    )
    val_ds = ManifestDataset(
        val_rows, Path(cfg.data.raw_root), eval_transform(cfg.model.img_size, dc["mean"], dc["std"])
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size * 2,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=device.type == "cuda",
    )

    counts = Counter(int(r["label_idx"]) for r in train_rows)
    if cfg.train.class_weight_power > 0:
        freq = torch.tensor([counts.get(i, 1) for i in range(num_classes)], dtype=torch.float)
        w = (freq.sum() / freq) ** cfg.train.class_weight_power
        weights = (w / w.mean()).to(device)
    else:
        weights = None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.train.label_smoothing)
    # all trainable-at-some-point params go in the optimizer; frozen ones get no grad and AdamW skips them
    params = [p for p in model.parameters() if p.requires_grad or cfg.train.lp_epochs > 0]
    if cfg.train.layer_decay > 0:
        optimizer = timm.optim.create_optimizer_v2(
            model, "adamw", lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, layer_decay=cfg.train.layer_decay
        )
        for pg in optimizer.param_groups:  # timm stores the scale; plain LambdaLR needs it baked into lr
            pg["lr"] = cfg.train.lr * pg.get("lr_scale", 1.0)
    else:
        optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    steps_per_epoch = len(train_ds) // cfg.train.batch_size  # drop_last
    total_steps = cfg.train.max_steps or cfg.train.epochs * steps_per_epoch
    lp_steps = min(cfg.train.lp_epochs * steps_per_epoch, total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(cfg.train.warmup_steps, total_steps, lp_steps, cfg.train.lp_lr_mult)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.train.amp == "fp16")

    state = {"epoch": 0, "step": 0, "batch_in_epoch": 0, "best_macro_f1": -1.0}
    ckpt_dir = run.path / "checkpoints"
    if run.resumed:
        ck = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        set_rng_state(ck["rng"])
        log.info(f"RESUMED from step {state['step']} (epoch {state['epoch']}, batch {state['batch_in_epoch']})")

    log.info(f"commit={g['commit']} branch={g['branch']} dirty={bool(g['status'])} run_dir={run.path}")
    log.info(f"device={device} seed={cfg.seed} amp={cfg.train.amp}")
    log.info(
        f"manifest={cfg.data.manifest} sha256={data_inputs['manifest']['sha256'][:12]} "
        f"train={len(train_rows)} val={len(val_rows)} classes={num_classes}"
    )
    log.info(f"model={cfg.model.name} params={count_params(model)} mean/std={dc['mean']}/{dc['std']}")
    log.info(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}")

    def save(tag: str = "last") -> None:
        atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "state": state,
                "rng": rng_state(),
                "config": cfg.to_dict(),
                "classes": classes,
                "data_config": dc,
                "commit": g["commit"],
            },
            ckpt_dir / f"{tag}.pt",
        )

    def save_best_weights() -> None:  # small inference artifact, no optimizer state
        atomic_save(
            {
                "model": model.state_dict(),
                "config": cfg.to_dict(),
                "classes": classes,
                "data_config": dc,
                "commit": g["commit"],
                "state": dict(state),
            },
            ckpt_dir / "best.pt",
        )

    model.train()
    last_ckpt_time = time.time()
    t_log, seen_since_log = time.time(), 0
    done = state["step"] >= total_steps
    while not done and state["epoch"] < math.ceil(total_steps / max(steps_per_epoch, 1)):
        epoch = state["epoch"]
        train_ds.set_epoch(epoch)
        if cfg.train.lp_epochs > 0:
            head_only = epoch < cfg.train.lp_epochs
            last_blocks = cfg.train.lp_unfreeze_blocks
            set_backbone_trainable(model, not head_only, last_blocks=last_blocks)
            if head_only or last_blocks == 0:
                phase = "head only (LP)"
            elif last_blocks > 0:
                phase = f"fine-tuning last {last_blocks} blocks and output norm"
            else:
                phase = "full fine-tuning"
            log.info(f"epoch {epoch}: {phase}")
        order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(cfg.seed + epoch)).tolist()
        order = order[state["batch_in_epoch"] * cfg.train.batch_size :]
        loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            sampler=order,
            drop_last=True,
            num_workers=cfg.train.num_workers,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(cfg.seed * 1000 + epoch * 100 + state["batch_in_epoch"]),
            pin_memory=device.type == "cuda",
            persistent_workers=False,
        )
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast_ctx(device, cfg.train.amp):
                loss = criterion(model(x).float(), y)
            if not torch.isfinite(loss):
                save("nan_state")
                raise FloatingPointError(f"non-finite loss {loss.item()} at step {state['step']}; state saved")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            state["step"] += 1
            state["batch_in_epoch"] += 1
            seen_since_log += len(y)

            if state["step"] % cfg.train.log_every == 0:
                dt = time.time() - t_log
                m = {
                    "step": state["step"],
                    "epoch": epoch,
                    "loss": loss.item(),
                    "lr": max(scheduler.get_last_lr()),
                    "grad_norm": float(gnorm),
                    "samples_per_s": seen_since_log / dt,
                    "mem_mb": device_memory_mb(device),
                }
                run.log_metrics(**m)
                log.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
                t_log, seen_since_log = time.time(), 0

            due = (
                state["step"] % cfg.train.ckpt_every_steps == 0
                or time.time() - last_ckpt_time > cfg.train.ckpt_every_minutes * 60
            )
            if due or stop["flag"]:
                save()
                last_ckpt_time = time.time()
                if stop["flag"]:
                    log.warning(f"{stop['signal']} received: saved checkpoint at step {state['step']}, exiting")
                    run.close()
                    return run.path
            if state["step"] >= total_steps:
                done = True
                break

        # end of epoch (or of max_steps): validate, track best
        rep, val_nll = evaluate(model, val_loader, device, cfg.train.amp, num_classes)
        ev = {
            "step": state["step"],
            "epoch": epoch,
            "split": "val",
            "val_nll": val_nll,
            **{k: rep[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "worst_class_recall", "worst_class")},
        }
        run.append_jsonl("evals.jsonl", [ev])
        run.log_metrics(**{f"val/{k}": v for k, v in ev.items()})
        log.info(
            f"EVAL epoch={epoch} step={state['step']} acc={rep['accuracy']:.4f} macro_f1={rep['macro_f1']:.4f} "
            f"worst_recall={rep['worst_class_recall']:.3f} ({classes[rep['worst_class']]}) nll={val_nll:.4f}"
        )
        if not done:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
        if rep["macro_f1"] > state["best_macro_f1"]:
            state["best_macro_f1"] = rep["macro_f1"]
            save_best_weights()
            log.info(f"new best macro_f1={rep['macro_f1']:.4f} -> checkpoints/best.pt")
        save()
        last_ckpt_time = time.time()

    log.info(f"DONE step={state['step']} best_val_macro_f1={state['best_macro_f1']:.4f}")
    (run.path / "DONE").write_text(json.dumps(state))
    run.close()
    return run.path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path)
    ap.add_argument("--resume", type=Path, help="existing run dir to resume")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.lr=3e-4")
    a = ap.parse_args()
    if a.resume:
        saved = json.loads((a.resume / "config.json").read_text())
        cfg = load_config(None)
        from plantdx.config import _apply

        _apply(cfg, saved)
    else:
        cfg = load_config(a.config, a.set)
    train(cfg, resume_dir=a.resume, launcher=a.config)


if __name__ == "__main__":
    main()
