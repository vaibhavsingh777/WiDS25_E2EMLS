# AGENTS.md

## Ignore list

Do not read or grep `legacy/`, `data/manifests/`, `uv.lock`, `runs/`, `artifacts/`, or `kaggle/` unless the prompt explicitly names the specific file.

## Commands

- Full suite (CI, only on request) — `uv run pytest -q`
- Single-file pytest (CI command scoped to one file) — `uv run pytest -q tests/test_serving.py` (substitute the relevant test path)
- Lint (CI) — `uv run ruff check src tests scripts`
- Format check (CI) — `uv run ruff format --check src tests scripts`

## Hard invariants

- Keep `src/plantdx/serve/` strictly torch-free, including transitive imports.
- Never alter the committed v2 manifests.
- Preserve atomic checkpointing and deterministic resume in `src/plantdx/train.py`.

## File map

Paths are relative to `src/plantdx/`.

- `__init__.py` — package initializer.
- `config.py` — configuration.
- `data/__init__.py` — data package initializer.
- `data/dataset.py` — image dataset and background augmentation.
- `data/manifest.py` — versioned manifests and duplicate-aware splits.
- `evaluate.py` — in-domain and PlantDoc evaluation with calibration.
- `export.py` — ONNX export, parity checks, and INT8 quantization.
- `metrics.py` — classification, calibration, and selective accuracy metrics.
- `models.py` — model definitions.
- `ood.py` — out-of-distribution scoring.
- `probe.py` — frozen-backbone linear probes.
- `py.typed` — package typing marker.
- `runlog.py` — run logging and provenance.
- `serve/__init__.py` — serving package initializer.
- `serve/app.py` — FastAPI inference service.
- `serve/batcher.py` — async dynamic batching and bounded queue.
- `serve/preprocess.py` — torch-free image preprocessing.
- `train.py` — training, checkpointing, and resume.

## Workflow rule

Inspect only files named in the prompt. Propose a brief plan before multi-file edits. Run only targeted pytest files unless asked for the full suite.

Before reporting a new experiment, evaluation, benchmark, or verification result, update `docs/DECISIONS.md` with the measured result, setup, provenance, limitations, and any decision it changes. Record failures and inconclusive results too. Consolidate duplicate results and honor explicit read-only requests.

Commit and push verified project milestones to the tracked GitHub branch as the project progresses. Keep commits scoped to authorized changes.

The user has a Kaggle API limit. Batch related runs in one job when practical, prefer milestone checks over frequent polling, and stop retrying when Kaggle reports that the limit has been reached.
