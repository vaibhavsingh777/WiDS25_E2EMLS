# Inference image: ONNX Runtime + FastAPI only (no torch). Build after exporting a model:
#   docker build --build-arg MODEL_DIR=artifacts/<train_run> -t plantdx-serve .
FROM ghcr.io/astral-sh/uv:0.13-python3.12-bookworm-slim AS build
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable

FROM python:3.12-slim-bookworm
ARG MODEL_DIR
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build --chown=app /app/.venv /app/.venv
COPY --chown=app ${MODEL_DIR}/meta.json ${MODEL_DIR}/model_int8.onnx ${MODEL_DIR}/model_fp32.onnx /models/
# fp32 by default: static INT8 cost 2.2 pts (PlantVillage) / 5.1 pts (PlantDoc) accuracy for this model.
# WEB_CONCURRENCY = uvicorn worker processes (preprocessing is GIL-bound; scale with processes).
ENV PATH=/app/.venv/bin:$PATH PLANTDX_MODEL_DIR=/models PLANTDX_VARIANT=fp32 PLANTDX_THREADS=2 \
    WEB_CONCURRENCY=4 PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/readyz').status!=200)"
CMD ["uvicorn", "plantdx.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
