"""Evaluate a checkpoint in-domain (PlantVillage test) and out-of-domain (PlantDoc).

    uv run python -m plantdx.evaluate --checkpoint runs/<run>/checkpoints/best.pt

Temperature is fit on the PlantVillage *validation* split only, then applied to every
test set. Per-sample predictions are appended to predictions_<set>.jsonl batch by
batch; each set's summary is written as soon as that set finishes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from plantdx.data.dataset import ManifestDataset, eval_transform, read_manifest
from plantdx.metrics import classification_report, expected_calibration_error, fit_temperature
from plantdx.models import build_model
from plantdx.runlog import RunDir, file_fingerprint
from plantdx.train import pick_device, subsample


def selective_accuracy(conf: np.ndarray, correct: np.ndarray, coverages=(1.0, 0.9, 0.8, 0.5)) -> dict:
    """Accuracy on the most-confident fraction of samples (abstain on the rest)."""
    order = np.argsort(-conf)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(conf))))
        out[f"acc@cov{int(c * 100)}"] = float(correct[order[:k]].mean())
    # area under the risk-coverage curve (lower is better)
    risks = np.cumsum(1 - correct[order]) / np.arange(1, len(conf) + 1)
    out["aurc"] = float(risks.mean())
    return out


@torch.no_grad()
def collect_logits(model, loader, device, rows, run: RunDir | None, name: str, classes, temperature: float = 1.0):
    logits_all, labels_all = [], []
    for x, y, idx in loader:
        logits = model(x.to(device)).float().cpu()
        logits_all.append(logits)
        labels_all.append(y)
        if run is not None:
            p = F.softmax(logits, 1)
            pt = F.softmax(logits / temperature, 1)
            conf, pred = p.max(1)
            run.append_jsonl(
                f"predictions_{name}.jsonl",
                [
                    {
                        "path": rows[i]["path"],
                        "label": classes[int(t)],
                        "pred": classes[int(k)],
                        "correct": bool(int(t) == int(k)),
                        "conf": float(c),
                        "conf_calibrated": float(pt[j].max()),
                    }
                    for j, (i, t, k, c) in enumerate(zip(idx.tolist(), y, pred, conf, strict=True))
                ],
            )
    return torch.cat(logits_all), torch.cat(labels_all)


def summarize(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    num_classes: int,
    present_only: bool,
    restrict_to: list[int] | None = None,
) -> dict:
    y = labels.numpy()
    probs = F.softmax(logits, 1).numpy()
    probs_t = F.softmax(logits / temperature, 1).numpy()
    pred = probs.argmax(1)
    rep = classification_report(y, pred, num_classes, labels_present_only=present_only)
    out = {k: rep[k] for k in ("n", "accuracy", "macro_f1", "balanced_accuracy", "worst_class_recall", "worst_class")}
    out["per_class_recall"] = rep["per_class_recall"]
    out["nll"] = float(F.cross_entropy(logits, labels).item())
    out["nll_calibrated"] = float(F.cross_entropy(logits / temperature, labels).item())
    out["ece"] = expected_calibration_error(probs, y)
    out["ece_calibrated"] = expected_calibration_error(probs_t, y)
    out["mean_confidence"] = float(probs.max(1).mean())
    out.update(selective_accuracy(probs_t.max(1), (pred == y).astype(float)))
    if restrict_to is not None:  # argmax only over classes that can occur in this dataset
        mask = torch.full((num_classes,), float("-inf"))
        mask[restrict_to] = 0
        rpred = (logits + mask).argmax(1).numpy()
        rrep = classification_report(y, rpred, num_classes, labels_present_only=True)
        out["restricted"] = {k: rrep[k] for k in ("accuracy", "macro_f1", "balanced_accuracy")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--plantdoc", type=Path, default=Path("data/manifests/plantdoc_v2.csv"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--max-samples", type=int, default=0, help="debug only")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg, classes, dc = ck["config"], ck["classes"], ck["data_config"]
    train_run = a.checkpoint.resolve().parents[1].name
    name = a.name or f"eval_{train_run}"
    if a.max_samples:
        name = f"debug_{name}"
    run = RunDir(name)
    run.enforce_clean_code()
    manifest = Path(cfg["data"]["manifest"])
    data_inputs = {
        "checkpoint": file_fingerprint(a.checkpoint, count_rows=False),
        "manifest": file_fingerprint(manifest, split="val (temperature) + test"),
        "plantdoc": file_fingerprint(a.plantdoc, split="ood test"),
    }
    g = run.write_provenance({"args": {k: str(v) for k, v in vars(a).items()}, "train_config": cfg}, data_inputs)
    log = run.logger
    device = pick_device()
    log.info(f"commit={g['commit']} checkpoint={a.checkpoint} (trained at {ck['commit'][:10]}) device={device}")

    model = build_model(cfg["model"]["name"], len(classes), pretrained=False, img_size=cfg["model"]["img_size"])
    model = model.to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tf = eval_transform(cfg["model"]["img_size"], dc["mean"], dc["std"])
    raw_root = Path(cfg["data"]["raw_root"])
    rows_all = read_manifest(manifest)
    sets = {
        "val": [r for r in rows_all if r["split"] == "val"],
        "test": [r for r in rows_all if r["split"] == "test"],
        "plantdoc": read_manifest(a.plantdoc),
    }
    sets = {k: subsample(v, a.max_samples, 0) for k, v in sets.items()}

    def loader(rows):
        ds = ManifestDataset(rows, raw_root, tf)
        return DataLoader(ds, batch_size=a.batch_size, num_workers=a.num_workers)

    val_logits, val_labels = collect_logits(model, loader(sets["val"]), device, sets["val"], None, "val", classes)
    t = fit_temperature(val_logits, val_labels)
    log.info(f"temperature fit on val (n={len(val_labels)}): T={t:.3f}")
    summary = {
        "temperature": t,
        "checkpoint": str(a.checkpoint),
        "train_commit": ck["commit"],
        "eval_commit": g["commit"],
    }
    pd_classes = sorted({int(r["label_idx"]) for r in sets["plantdoc"]})
    for name_, present_only, restrict in (("test", False, None), ("plantdoc", True, pd_classes)):
        lg, lb = collect_logits(model, loader(sets[name_]), device, sets[name_], run, name_, classes, t)
        s = summarize(lg, lb, t, len(classes), present_only, restrict)
        s["worst_class_name"] = classes[s["worst_class"]]
        summary[name_] = s
        (run.path / f"summary_{name_}.json").write_text(json.dumps(s, indent=2))
        msg = (
            f"[{name_}] n={s['n']} acc={s['accuracy']:.4f} macro_f1={s['macro_f1']:.4f} "
            f"worst={s['worst_class_recall']:.3f} ({s['worst_class_name']}) "
            f"ece={s['ece']:.4f}->{s['ece_calibrated']:.4f} acc@cov50={s['acc@cov50']:.4f}"
        )
        if restrict:
            msg += f" restricted_acc={s['restricted']['accuracy']:.4f}"
        log.info(msg)
    (run.path / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"wrote {run.path}")
    run.close()


if __name__ == "__main__":
    main()
