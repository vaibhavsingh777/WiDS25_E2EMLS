#!/usr/bin/env bash
# Benchmark the service: {fp32, int8} x {no batching, dynamic batching} x concurrency sweep.
# Usage: scripts/bench_serving.sh artifacts/<train_run> [duration_s]
# Run on an otherwise idle machine; results -> runs/<ts>_bench_serving/loadtest.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_DIR=$1; DUR=${2:-20}; PORT=8765
OUT="runs/$(date +%Y%m%d-%H%M%S)_bench_serving"; mkdir -p "$OUT"
{ git rev-parse HEAD; git status --porcelain; } > "$OUT/git.txt"
echo "$0 $*" > "$OUT/command.txt"; cp "$MODEL_DIR/meta.json" "$OUT/"; sysctl -n machdep.cpu.brand_string hw.ncpu > "$OUT/env.txt" 2>/dev/null || true
for VARIANT in fp32 int8; do
  for MB in 1 32; do
    PLANTDX_MODEL_DIR="$MODEL_DIR" PLANTDX_VARIANT=$VARIANT PLANTDX_MAX_BATCH=$MB PLANTDX_MAX_WAIT_MS=5 \
      uv run uvicorn plantdx.serve.app:app --port $PORT --log-level warning > "$OUT/server_${VARIANT}_mb${MB}.log" 2>&1 &
    SERVER=$!
    until curl -sf "http://127.0.0.1:$PORT/readyz" > /dev/null; do sleep 0.5; done
    for C in 1 8 32 64; do
      uv run python scripts/loadtest.py --url "http://127.0.0.1:$PORT" --concurrency $C --duration "$DUR" \
        --label "${VARIANT}_mb${MB}" --out "$OUT/loadtest.jsonl"
    done
    curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_${VARIANT}_mb${MB}.txt"
    kill $SERVER; wait $SERVER 2>/dev/null || true
  done
done
echo "results: $OUT/loadtest.jsonl"
