"""Preprocessing cost and accuracy impact of JPEG draft decoding (train/serve skew check).

uv run python scripts/bench_preprocess.py --model-dir artifacts/<run> [--n 0]
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from plantdx.serve.preprocess import decode, preprocess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--manifest", default="data/manifests/plantdoc_v2.csv")
    ap.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--n", type=int, default=0, help="0 = all rows")
    a = ap.parse_args()
    meta = json.loads((a.model_dir / "meta.json").read_text())
    sess = ort.InferenceSession(str(a.model_dir / "model_fp32.onnx"), providers=["CPUExecutionProvider"])
    rows = list(csv.DictReader(open(a.manifest)))
    rows = rows[: a.n] if a.n else rows
    short = int(meta["img_size"] * 256 / 224)
    res = {}
    for mode, min_side in (("full_decode", None), ("draft_decode", short)):
        times, preds, xs = [], [], []
        for r in rows:
            data = (a.raw_root / r["path"]).read_bytes()
            t0 = time.perf_counter()
            x = preprocess(decode(data, min_side), meta["img_size"], meta["mean"], meta["std"])
            times.append((time.perf_counter() - t0) * 1000)
            xs.append(x)
            if len(xs) == 64:
                preds.extend(sess.run(None, {"input": np.stack(xs)})[0].argmax(1).tolist())
                xs = []
        if xs:
            preds.extend(sess.run(None, {"input": np.stack(xs)})[0].argmax(1).tolist())
        t = np.array(times)
        acc = float(np.mean([p == int(r["label_idx"]) for p, r in zip(preds, rows, strict=True)]))
        res[mode] = {
            "n": len(rows),
            "p50_ms": float(np.percentile(t, 50)),
            "p90_ms": float(np.percentile(t, 90)),
            "p99_ms": float(np.percentile(t, 99)),
            "mean_ms": float(t.mean()),
            "accuracy": acc,
            "preds": preds,
        }
    agree = float(np.mean(np.array(res["full_decode"]["preds"]) == np.array(res["draft_decode"]["preds"])))
    for m in res.values():
        m.pop("preds")
    res["prediction_agreement"] = agree
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
