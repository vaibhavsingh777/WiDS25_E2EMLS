#!/usr/bin/env bash
# Extra overrides: EXTRA="--set a=b --set c=d" scripts/resume_test.sh
# Kill a debug run with SIGTERM mid-training, resume it, print the logs to compare with a reference.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="debug_resume_test_$(date +%s)"
uv run python -m plantdx.train --config configs/train/debug.yaml --set run_name="$TAG" ${EXTRA:-} > /dev/null 2>&1 &
PID=$!
RUN=""
while [ -z "$RUN" ]; do RUN=$(ls -d runs/debug/*_"$TAG" 2>/dev/null | head -1 || true); sleep 0.5; done
until grep -q "step=25 " "$RUN/train.log" 2>/dev/null; do sleep 0.2; done
kill -TERM $(pgrep -f "run_name=$TAG" | grep -v "^$PID$" || echo $PID)
wait $PID || true
echo "== after SIGTERM =="; grep -E "SIGTERM|step=2[0-9] " "$RUN/train.log" | tail -3
uv run python -m plantdx.train --resume "$RUN" > "$RUN/resume_stdout.log" 2>&1 || { tail -20 "$RUN/resume_stdout.log"; exit 1; }
echo "== after resume =="; grep -E "RESUMED|step=(30|35|40) |EVAL|DONE" "$RUN/train.log"
echo "RUN=$RUN"
