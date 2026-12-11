"""Export a checkpoint to ONNX (fp32 + static INT8) and verify both.

    uv run python -m plantdx.export --checkpoint runs/<run>/checkpoints/best.pt \
        --eval-summary runs/<eval_run>/summary.json

Writes artifacts/<train_run>/{model_fp32.onnx, model_int8.onnx, meta.json} and a run dir
with parity, accuracy (PlantVillage test + PlantDoc) and CPU latency for each variant.
INT8 calibration uses *training* images only.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from plantdx.data.dataset import read_manifest
from plantdx.metrics import classification_report
from plantdx.models import build_model
from plantdx.runlog import REPO_ROOT, RunDir, file_fingerprint, sha256_file
from plantdx.serve.preprocess import preprocess


def load_batch(rows, raw_root: Path, meta: dict) -> np.ndarray:
    return np.stack(
        [
            preprocess(Image.open(raw_root / r["path"]).convert("RGB"), meta["img_size"], meta["mean"], meta["std"])
            for r in rows
        ]
    )


class Calib(CalibrationDataReader):
    def __init__(self, rows, raw_root, meta, batch=16):
        self.chunks = [rows[i : i + batch] for i in range(0, len(rows), batch)]
        self.raw_root, self.meta, self.i = raw_root, meta, 0

    def get_next(self):
        if self.i >= len(self.chunks):
            return None
        x = load_batch(self.chunks[self.i], self.raw_root, self.meta)
        self.i += 1
        return {"input": x}


def session(path: Path, threads: int = 0) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_eval(sess, rows, raw_root, meta, run: RunDir, tag: str, bs: int = 64) -> dict:
    ys, preds = [], []
    for i in range(0, len(rows), bs):
        chunk = rows[i : i + bs]
        logits = sess.run(None, {"input": load_batch(chunk, raw_root, meta)})[0]
        p = logits.argmax(1)
        ys.extend(int(r["label_idx"]) for r in chunk)
        preds.extend(int(v) for v in p)
        run.append_jsonl(
            f"predictions_{tag}.jsonl",
            [
                {"path": r["path"], "label_idx": int(r["label_idx"]), "pred": int(v)}
                for r, v in zip(chunk, p, strict=True)
            ],
        )
    rep = classification_report(np.array(ys), np.array(preds), len(meta["classes"]), labels_present_only=True)
    return {k: rep[k] for k in ("n", "accuracy", "macro_f1", "worst_class_recall")}


def latency(sess, img_size: int, batch: int, iters: int = 50) -> dict:
    x = np.random.default_rng(0).standard_normal((batch, 3, img_size, img_size)).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {
        "batch": batch,
        "p50_ms": float(np.percentile(ts, 50)),
        "p99_ms": float(np.percentile(ts, 99)),
        "imgs_per_s": float(batch * 1000 / np.median(ts)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--eval-summary", type=Path, help="evaluate.py summary.json (for the temperature)")
    ap.add_argument("--plantdoc", type=Path, default=Path("data/manifests/plantdoc_v2.csv"))
    ap.add_argument("--calib-samples", type=int, default=512)
    ap.add_argument("--eval-samples", type=int, default=0, help="0 = full test sets")
    ap.add_argument("--abstain-below", type=float, default=0.6, help="calibrated confidence threshold")
    a = ap.parse_args()

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg, classes, dc = ck["config"], ck["classes"], ck["data_config"]
    train_run = a.checkpoint.resolve().parents[1].name
    run = RunDir(("debug_" if a.eval_samples else "") + f"export_{train_run}")
    run.enforce_clean_code()
    manifest = Path(cfg["data"]["manifest"])
    inputs = {
        "checkpoint": file_fingerprint(a.checkpoint, count_rows=False),
        "manifest": file_fingerprint(manifest, split="train (calibration) + test"),
        "plantdoc": file_fingerprint(a.plantdoc, split="ood test"),
    }
    g = run.write_provenance({"args": {k: str(v) for k, v in vars(a).items()}}, inputs)
    log = run.logger
    out = REPO_ROOT / "artifacts" / train_run
    out.mkdir(parents=True, exist_ok=True)

    temperature = 1.0
    if a.eval_summary:
        temperature = json.loads(a.eval_summary.read_text())["temperature"]
    meta = {
        "classes": classes,
        "img_size": cfg["model"]["img_size"],
        "mean": list(dc["mean"]),
        "std": list(dc["std"]),
        "temperature": temperature,
        "abstain_below": a.abstain_below,
        "model_name": cfg["model"]["name"],
        "source_checkpoint": str(a.checkpoint),
        "source_checkpoint_sha256": inputs["checkpoint"]["sha256"],
        "train_commit": ck["commit"],
        "export_commit": g["commit"],
    }

    # 1. fp32 export
    model = build_model(cfg["model"]["name"], len(classes), pretrained=False, img_size=cfg["model"]["img_size"])
    model.load_state_dict(ck["model"])
    model.eval()
    fp32 = out / "model_fp32.onnx"
    dummy = torch.randn(2, 3, meta["img_size"], meta["img_size"])
    torch.onnx.export(
        model,
        (dummy,),
        str(fp32),
        input_names=["input"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=256)}},
        external_data=False,
    )
    log.info(f"exported {fp32} ({fp32.stat().st_size / 2**20:.1f} MB)")

    raw_root = Path(cfg["data"]["raw_root"])
    rows = read_manifest(manifest)
    rng = random.Random(0)
    test_rows = [r for r in rows if r["split"] == "test"]
    pd_rows = read_manifest(a.plantdoc)
    if a.eval_samples:
        test_rows, pd_rows = rng.sample(test_rows, a.eval_samples), rng.sample(pd_rows, a.eval_samples)

    # 2. parity torch vs ORT on real images
    probe = load_batch(test_rows[:32], raw_root, meta)
    with torch.no_grad():
        ref = model(torch.from_numpy(probe)).numpy()
    got = session(fp32).run(None, {"input": probe})[0]
    parity = {
        "max_abs_logit_diff": float(np.abs(ref - got).max()),
        "argmax_agreement": float((ref.argmax(1) == got.argmax(1)).mean()),
    }
    log.info(f"fp32 parity vs torch: {parity}")
    if parity["argmax_agreement"] < 1.0 or parity["max_abs_logit_diff"] > 1e-3:
        raise RuntimeError(f"ONNX export does not match torch: {parity}")

    # 3. static INT8 (QDQ, per-channel), calibrated on training images
    pre = out / "model_fp32_pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    calib_rows = rng.sample([r for r in rows if r["split"] == "train"], a.calib_samples)
    int8 = out / "model_int8.onnx"
    quantize_static(
        str(pre),
        str(int8),
        Calib(calib_rows, raw_root, meta),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    log.info(f"quantized {int8} ({int8.stat().st_size / 2**20:.1f} MB), calibrated on {len(calib_rows)} train images")

    # 4. accuracy + latency per variant
    report = {"parity": parity, "variants": {}}
    for tag, path in (("fp32", fp32), ("int8", int8)):
        sess = session(path)
        v = {"size_mb": path.stat().st_size / 2**20, "sha256": sha256_file(path)}
        v["plantvillage_test"] = ort_eval(sess, test_rows, raw_root, meta, run, f"{tag}_test")
        v["plantdoc"] = ort_eval(sess, pd_rows, raw_root, meta, run, f"{tag}_plantdoc")
        v["latency_cpu"] = [latency(sess, meta["img_size"], b) for b in (1, 8, 32)]
        report["variants"][tag] = v
        (run.path / f"export_{tag}.json").write_text(json.dumps(v, indent=2))
        log.info(f"[{tag}] {json.dumps(v)}")
        meta[f"{tag}_sha256"] = v["sha256"]
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (run.path / "meta.json").write_text(json.dumps(meta, indent=2))
    (run.path / "export_report.json").write_text(json.dumps(report, indent=2))
    log.info(f"artifacts in {out}")
    run.close()


if __name__ == "__main__":
    main()
