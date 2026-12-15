"""Model factory on top of timm."""

from __future__ import annotations

import timm
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer


def is_vit(name: str) -> bool:
    return name.startswith(("vit_", "eva", "deit"))


def build_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    drop_rate: float = 0.0,
    img_size: int = 224,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    kwargs = {"img_size": img_size} if is_vit(name) else {}  # ViTs resample position embeddings to img_size
    if drop_path_rate:
        kwargs["drop_path_rate"] = drop_path_rate
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate, **kwargs)
    set_backbone_trainable(model, not freeze_backbone)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool, *, last_blocks: int = -1) -> None:
    """Freeze/unfreeze everything except the classifier head (used for LP-FT)."""
    if last_blocks != -1 and (not isinstance(model, VisionTransformer) or not 0 <= last_blocks <= len(model.blocks)):
        raise ValueError("last_blocks must be -1 or between 0 and the number of ViT blocks")
    trainable_ids = {id(p) for p in model.get_classifier().parameters()}
    if trainable and last_blocks > 0:
        modules = (*list(model.blocks)[-last_blocks:], model.norm, model.fc_norm)
        trainable_ids.update(id(p) for module in modules for p in module.parameters())
    for p in model.parameters():
        p.requires_grad = (trainable and last_blocks == -1) or id(p) in trainable_ids


def data_config(model: nn.Module) -> dict:
    cfg = timm.data.resolve_data_config({}, model=model)
    return {"mean": tuple(cfg["mean"]), "std": tuple(cfg["std"]), "input_size": cfg["input_size"]}


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
