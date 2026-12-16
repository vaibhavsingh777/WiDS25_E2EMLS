"""Typed config loaded from YAML with dotted CLI overrides (--set train.lr=3e-4)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataCfg:
    manifest: str = "data/manifests/plantvillage_v2.csv"
    classes: str = "data/manifests/classes_v2.json"
    raw_root: str = "data/raw"
    max_train_samples: int = 0  # 0 = all (debug runs use a small subset)
    max_eval_samples: int = 0


@dataclass
class ModelCfg:
    name: str = "mobilenetv3_large_100.ra_in1k"
    pretrained: bool = True
    freeze_backbone: bool = False
    drop_rate: float = 0.2
    drop_path_rate: float = 0.0  # stochastic depth (ViTs)
    img_size: int = 224


@dataclass
class TrainCfg:
    epochs: int = 5
    max_steps: int = 0  # 0 = epochs * steps_per_epoch
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_steps: int = 200
    label_smoothing: float = 0.1
    class_weight_power: float = 0.5  # loss weight = (1/freq)^p, p=0 disables
    bg_replace_p: float = 0.0  # background-replacement augmentation probability
    field_scene_p: float = 0.0  # fraction of background replacements using scaled leaf scenes
    grad_clip: float = 1.0
    layer_decay: float = 0.0  # layer-wise LR decay (ViTs), 0 = off; lr of block i = lr * decay^(depth - i)
    lp_epochs: int = 0  # LP-FT: train only the head for the first N epochs, then unfreeze the backbone
    lp_unfreeze_blocks: int = -1  # -1 = full backbone, 0 = head only, positive = final ViT blocks and output norm
    lp_lr_mult: float = 10.0  # LR multiplier during the head-only phase
    amp: str = "none"  # none | bf16 | fp16
    num_workers: int = 6
    log_every: int = 25
    ckpt_every_steps: int = 500
    ckpt_every_minutes: float = 15.0


@dataclass
class Config:
    run_name: str = "baseline"
    seed: int = 1234
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce(value: str, target: Any) -> Any:
    if isinstance(target, bool):
        return value.lower() in {"1", "true", "yes", "on"}
    if isinstance(target, int):
        return int(value)
    if isinstance(target, float):
        return float(value)
    return value


def _apply(obj: Any, data: dict[str, Any], prefix: str = "") -> None:
    for k, v in data.items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key {prefix}{k}")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            _apply(cur, v, f"{prefix}{k}.")
        else:
            setattr(obj, k, v)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path:
        _apply(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        *parents, leaf = key.split(".")
        obj = cfg
        for p in parents:
            obj = getattr(obj, p)
        if not hasattr(obj, leaf):
            raise KeyError(f"unknown config key {key}")
        setattr(obj, leaf, _coerce(raw, getattr(obj, leaf)))
    return cfg
