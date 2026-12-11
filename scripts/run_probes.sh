#!/usr/bin/env bash
# Phase 1b: linear probes on frozen backbones (control: the same MobileNetV3 we fine-tuned).
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked
for bb in ${BACKBONES:-mobilenetv3_large_100.ra_in1k vit_small_patch14_dinov2.lvd142m vit_base_patch16_clip_224.openai vit_base_patch14_dinov2.lvd142m}; do
  uv run python -m plantdx.probe --backbone "$bb"
done
