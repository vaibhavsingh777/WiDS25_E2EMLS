#!/usr/bin/env bash
# Push kaggle/run_kaggle.py as a PRIVATE Kaggle script kernel on a T4 GPU, pinned to the current commit.
#   MODE=smoke CONFIGS="configs/train/dinov2_s_lpft.yaml" SEEDS="1234" scripts/kaggle_push.sh
# Refuses to push if the working tree is dirty or HEAD is not on GitHub (Kaggle clones from there).
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${MODE:-smoke}
CONFIGS=${CONFIGS:-configs/train/dinov2_s_lpft.yaml}
SEEDS=${SEEDS:-1234}
SLUG=${SLUG:-plantdx-train}
KAGGLE_USER=${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}

if [ -n "$(git status --porcelain -- src configs scripts kaggle pyproject.toml uv.lock)" ]; then
  echo "refusing: uncommitted changes" >&2; exit 1
fi
COMMIT=$(git rev-parse HEAD)
git fetch --quiet origin
if ! git branch -r --contains "$COMMIT" | grep -q origin/; then
  echo "refusing: $COMMIT is not pushed to origin" >&2; exit 1
fi
REPO=$(git config --get remote.origin.url)

BUILD=$(mktemp -d)
sed -e "s|__REPO__|$REPO|" -e "s|__COMMIT__|$COMMIT|" -e "s|__CONFIGS__|$CONFIGS|" \
    -e "s|__MODE__|$MODE|" -e "s|__SEEDS__|$SEEDS|" kaggle/run_kaggle.py > "$BUILD/run_kaggle.py"
cat > "$BUILD/kernel-metadata.json" <<EOF
{
  "id": "$KAGGLE_USER/$SLUG",
  "title": "$SLUG",
  "code_file": "run_kaggle.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
EOF
grep -q '"is_private": true' "$BUILD/kernel-metadata.json"
echo "pushing $KAGGLE_USER/$SLUG (private) commit=$COMMIT mode=$MODE configs=[$CONFIGS] seeds=[$SEEDS]"
uvx --from kaggle --with six kaggle kernels push -p "$BUILD" --accelerator NvidiaTeslaT4
mkdir -p runs/kaggle_pushes
echo "$(date -u +%FT%TZ) $KAGGLE_USER/$SLUG commit=$COMMIT mode=$MODE configs=[$CONFIGS] seeds=[$SEEDS]" >> runs/kaggle_pushes/log.txt
