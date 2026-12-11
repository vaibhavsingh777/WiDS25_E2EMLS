"""Linear probe on frozen pretrained features: does a better *representation* fix the field gap?

    uv run python -m plantdx.probe --backbone vit_small_patch14_dinov2.lvd142m

1. Extract pooled features of a frozen timm backbone (eval transform, no augmentation)
   for PlantVillage train/val/test and PlantDoc. Each split is saved to
   features/<split>.npz when it finishes; a restarted run (--resume <run dir>) skips
   splits that are already done.
2. Train a multinomial logistic-regression head on the train features. Weight decay is
   picked by PlantVillage *val* NLL only; PlantDoc is never used for any choice.
3. Fit temperature on val, then report PV test and PlantDoc exactly as evaluate.py does.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from plantdx.data.dataset import ManifestDataset, eval_transform, read_manifest
from plantdx.evaluate import summarize
from plantdx.metrics import fit_temperature
from plantdx.runlog import RunDir, file_fingerprint
from plantdx.train import pick_device, subsample

WEIGHT_DECAYS = (0.0, 1e-4, 1e-3, 1e-2)


def build_backbone(name: str, img_size: int) -> tuple[torch.nn.Module, dict]:
    kwargs = {"img_size": img_size} if "vit" in name or "eva" in name else {}
    model = timm.create_model(name, pretrained=True, num_classes=0, **kwargs)
    cfg = timm.data.resolve_data_config({}, model=model)
    return model.eval(), {"mean": tuple(cfg["mean"]), "std": tuple(cfg["std"]), "img_size": img_size}


@torch.no_grad()
def extract(model, rows, raw_root, tf, device, batch_size, num_workers, log, split) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ManifestDataset(rows, raw_root, tf), batch_size=batch_size, num_workers=num_workers)
    feats, labels = [], []
    t0 = time.time()
    for i, (x, y, _) in enumerate(loader):
        feats.append(model(x.to(device)).float().cpu().numpy())
        labels.append(y.numpy())
        if i % 50 == 0:
            n = sum(len(f) for f in feats)
            log.info(f"[{split}] {n}/{len(rows)} ({n / max(time.time() - t0, 1e-6):.0f} img/s)")
    return np.concatenate(feats), np.concatenate(labels)


def train_head(xtr, ytr, xva, yva, num_classes, wd, epochs, device, seed) -> tuple[torch.nn.Linear, float]:
    """Full-feature-matrix logistic regression with AdamW; returns head and val NLL."""
    g = torch.Generator().manual_seed(seed)
    head = torch.nn.Linear(xtr.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=wd)
    xtr, ytr = xtr.to(device), ytr.to(device)
    steps_per_epoch = (len(xtr) + 1023) // 1024
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), generator=g).to(device)
        for b in range(steps_per_epoch):
            idx = perm[b * 1024 : (b + 1) * 1024]
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        nll = F.cross_entropy(head(xva.to(device)), yva.to(device)).item()
    return head, nll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/plantvillage_v2.csv"))
    ap.add_argument("--classes", type=Path, default=Path("data/manifests/classes_v2.json"))
    ap.add_argument("--plantdoc", type=Path, default=Path("data/manifests/plantdoc_v2.csv"))
    ap.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-samples", type=int, default=0, help="debug only")
    ap.add_argument("--resume", type=Path, default=None, help="run dir to continue")
    a = ap.parse_args()

    name = f"probe_{a.backbone.split('.')[0]}"
    if a.max_samples:
        name = f"debug_{name}"
    run = RunDir(name, resume_dir=a.resume)
    run.enforce_clean_code()
    data_inputs = {
        "manifest": file_fingerprint(a.manifest, split="train/val/test"),
        "classes": file_fingerprint(a.classes, count_rows=False),
        "plantdoc": file_fingerprint(a.plantdoc, split="ood test"),
    }
    if run.resumed:
        run.check_data_unchanged(data_inputs)
    g = run.write_provenance({"args": {k: str(v) for k, v in vars(a).items()}}, data_inputs)
    log = run.logger
    torch.manual_seed(a.seed)
    device = pick_device()
    classes = json.loads(a.classes.read_text())
    model, dc = build_backbone(a.backbone, a.img_size)
    model.to(device)
    log.info(f"commit={g['commit']} backbone={a.backbone} dim={model.num_features} data_config={dc} device={device}")
    tf = eval_transform(a.img_size, dc["mean"], dc["std"])

    rows_all = read_manifest(a.manifest)
    sets = {s: [r for r in rows_all if r["split"] == s] for s in ("train", "val", "test")}
    sets["plantdoc"] = read_manifest(a.plantdoc)
    sets = {k: subsample(v, a.max_samples, 0) for k, v in sets.items()}

    fdir = run.path / "features"
    fdir.mkdir(exist_ok=True)
    feats = {}
    for split, rows in sets.items():
        f = fdir / f"{split}.npz"
        if f.exists():
            d = np.load(f)
            log.info(f"[{split}] reusing {f} ({len(d['y'])} rows)")
        else:
            x, y = extract(model, rows, a.raw_root, tf, device, a.batch_size, a.num_workers, log, split)
            tmp = fdir / f"{split}.tmp.npz"
            np.savez(tmp, x=x, y=y)
            tmp.replace(f)
            d = np.load(f)
        assert len(d["y"]) == len(rows), f"{split}: feature rows {len(d['y'])} != manifest rows {len(rows)}"
        feats[split] = (torch.from_numpy(d["x"]).float(), torch.from_numpy(d["y"]).long())

    # standardize with train statistics only
    mu, sd = feats["train"][0].mean(0), feats["train"][0].std(0) + 1e-6
    feats = {k: ((x - mu) / sd, y) for k, (x, y) in feats.items()}
    xtr, ytr = feats["train"]
    xva, yva = feats["val"]
    best = None
    for wd in WEIGHT_DECAYS:
        head, nll = train_head(xtr, ytr, xva, yva, len(classes), wd, a.epochs, device, a.seed)
        log.info(f"wd={wd:g} val_nll={nll:.4f}")
        run.log_metrics(weight_decay=wd, val_nll=nll)
        if best is None or nll < best[1]:
            best = (wd, nll, head)
    wd, _, head = best
    log.info(f"selected wd={wd:g} by val NLL")
    head.cpu().eval()
    with torch.no_grad():
        logits = {k: head(x) for k, (x, _) in feats.items()}
    t = fit_temperature(logits["val"], yva)
    log.info(f"temperature fit on val: T={t:.3f}")
    summary = {"backbone": a.backbone, "img_size": a.img_size, "weight_decay": wd, "temperature": t}
    summary["commit"] = g["commit"]
    pd_classes = sorted({int(r["label_idx"]) for r in sets["plantdoc"]})
    for split, present_only, restrict in (("test", False, None), ("plantdoc", True, pd_classes)):
        y = feats[split][1]
        s = summarize(logits[split], y, t, len(classes), present_only, restrict)
        s["worst_class_name"] = classes[s["worst_class"]]
        summary[split] = s
        (run.path / f"summary_{split}.json").write_text(json.dumps(s, indent=2))
        p = F.softmax(logits[split], 1)
        pt = F.softmax(logits[split] / t, 1)
        run.append_jsonl(
            f"predictions_{split}.jsonl",
            [
                {
                    "path": r["path"],
                    "label": classes[int(yy)],
                    "pred": classes[int(pp.argmax())],
                    "correct": bool(int(pp.argmax()) == int(yy)),
                    "conf": float(pp.max()),
                    "conf_calibrated": float(qq.max()),
                }
                for r, yy, pp, qq in zip(sets[split], y, p, pt, strict=True)
            ],
        )
        msg = (
            f"[{split}] n={s['n']} acc={s['accuracy']:.4f} macro_f1={s['macro_f1']:.4f} "
            f"ece={s['ece']:.4f}->{s['ece_calibrated']:.4f} acc@cov50={s['acc@cov50']:.4f}"
        )
        if restrict:
            msg += f" restricted_acc={s['restricted']['accuracy']:.4f}"
        log.info(msg)
    (run.path / "summary.json").write_text(json.dumps(summary, indent=2))
    (run.path / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log.info(f"wrote {run.path}")
    run.close()


if __name__ == "__main__":
    main()
