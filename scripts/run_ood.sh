#!/usr/bin/env bash
# Shift detection (MSP vs kNN vs Mahalanobis) on every finished probe run's cached features.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked
for d in runs/*_probe_*/; do
  [ -f "$d/DONE" ] && uv run python -m plantdx.ood --probe-run "${d%/}"
done
