#!/usr/bin/env bash
# Benchmark the service: {fp32, int8} x {no batching, dynamic batching} x concurrency sweep.
# Usage: scripts/bench_serving.sh artifacts/<train_run> [duration_s]
# Run on an otherwise idle machine; results -> runs/<ts>_bench_serving/loadtest.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_DIR=$1; DUR=${2:-20}; PORT=8765
VARIANTS=${VARIANTS:-"fp32 int8"}; BATCHES=${BATCHES:-"1 32"}; CONCS=${CONCS:-"1 8 32 64"}; WORKERS=${WORKERS:-1}
THREADS=${THREADS:-0}
OUT="runs/$(date +%Y%m%d-%H%M%S)_bench_serving_w${WORKERS:-1}"; mkdir -p "$OUT"
{ git rev-parse HEAD; git status --porcelain; } > "$OUT/git.txt"
echo "$0 $*" > "$OUT/command.txt"; cp "$MODEL_DIR/meta.json" "$OUT/"; sysctl -n machdep.cpu.brand_string hw.ncpu > "$OUT/env.txt" 2>/dev/null || true
for VARIANT in $VARIANTS; do
  for MB in $BATCHES; do
    PLANTDX_MODEL_DIR="$MODEL_DIR" PLANTDX_VARIANT=$VARIANT PLANTDX_MAX_BATCH=$MB PLANTDX_MAX_WAIT_MS=5 PLANTDX_THREADS=$THREADS \
      uv run uvicorn plantdx.serve.app:app --port $PORT --workers "$WORKERS" --log-level warning > "$OUT/server_${VARIANT}_mb${MB}.log" 2>&1 &
    SERVER=$!
    until curl -sf "http://127.0.0.1:$PORT/readyz" > /dev/null; do sleep 0.5; done
    for C in $CONCS; do
      uv run python scripts/loadtest.py --url "http://127.0.0.1:$PORT" --concurrency $C --duration "$DUR" \
        --label "${VARIANT}_mb${MB}_w${WORKERS}_t${THREADS}" --out "$OUT/loadtest.jsonl"
    done
    curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_${VARIANT}_mb${MB}.txt"
    kill $SERVER; wait $SERVER 2>/dev/null || true
  done
done
echo "results: $OUT/loadtest.jsonl"
