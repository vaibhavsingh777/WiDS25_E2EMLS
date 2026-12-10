#!/usr/bin/env bash
# Phase 1 experiment: does background replacement close the lab->field gap?
# Runs sequentially (one GPU). Each run writes its own runs/<ts>_<name>/ dir.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked -q
for cfg in configs/train/baseline.yaml configs/train/bgaug.yaml; do
  uv run python -m plantdx.train --config "$cfg"
done
