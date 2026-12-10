#!/usr/bin/env bash
# Download PlantVillage (color + segmented) and PlantDoc at pinned commits.
# Idempotent: skips a dataset whose checkout already exists at the pinned commit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"

PV_URL=https://github.com/spMohanty/PlantVillage-Dataset
PV_SHA=7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
PD_URL=https://github.com/pratikkayal/PlantDoc-Dataset
PD_SHA=5467f6012d78d1c446145d5f582da6096f852ae8

fetch() { # url sha dir [sparse paths...]
  local url=$1 sha=$2 dir=$3; shift 3
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD)" = "$sha" ]; then
    echo "[skip] $dir already at $sha"; return
  fi
  git clone --filter=blob:none --no-checkout "$url" "$dir"
  if [ $# -gt 0 ]; then git -C "$dir" sparse-checkout set "$@"; fi
  git -C "$dir" checkout "$sha"
  echo "[done] $dir @ $sha"
}

fetch "$PD_URL" "$PD_SHA" "$RAW/PlantDoc"
fetch "$PV_URL" "$PV_SHA" "$RAW/PlantVillage" raw/color raw/segmented
