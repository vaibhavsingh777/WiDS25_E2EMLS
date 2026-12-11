"""Shift detection on frozen-backbone features: can we tell a field photo from a lab photo?

    uv run python -m plantdx.ood --probe-run runs/<ts>_probe_vit_base_patch14_dinov2

Temperature scaling made PlantDoc *more* over-confident, so max-softmax confidence (MSP) is a
poor abstain signal under shift. Here we compare three scores, higher = "looks unfamiliar":

* ``msp``         1 - max softmax of the linear head (the baseline we already know fails)
* ``knn``         1 - cosine similarity to the k-th nearest PlantVillage *train* feature (Sun et al., 2022)
* ``mahalanobis`` min over classes of Mahalanobis distance, class means + shared Ledoit-Wolf covariance
                  fit on train (Lee et al., 2018)

Everything is fit on PlantVillage train; the operating threshold for each score is the 95th
percentile on PlantVillage *val* (keep 95% of in-domain images). PlantDoc is used only to measure.
k is fixed a priori (k=10); the k sweep in the summary is a sensitivity analysis, not a selection.

Outputs (run dir): scores.jsonl (per test/plantdoc sample), summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from plantdx.evaluate import selective_accuracy
from plantdx.probe import train_head
from plantdx.runlog import RunDir, file_fingerprint

K_DEFAULT = 10
K_SWEEP = (1, 5, 10, 50, 200)


def knn_scores(
    train: torch.Tensor, query: torch.Tensor, ks: tuple[int, ...], chunk: int = 2048
) -> dict[int, np.ndarray]:
    """1 - cosine similarity to the k-th nearest train feature, for each k."""
    tr = F.normalize(train, dim=1)
    kmax = max(ks)
    out = {k: [] for k in ks}
    for i in range(0, len(query), chunk):
        sims = F.normalize(query[i : i + chunk], dim=1) @ tr.T
        top = sims.topk(kmax, dim=1).values
        for k in ks:
            out[k].append((1 - top[:, k - 1]).numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


class Mahalanobis:
    def __init__(self, x: np.ndarray, y: np.ndarray, num_classes: int):
        self.means = np.stack([x[y == c].mean(0) for c in range(num_classes)])
        centered = x - self.means[y]
        self.precision = LedoitWolf().fit(centered).precision_

    def score(self, x: np.ndarray, chunk: int = 2048) -> np.ndarray:
        out = []
        for i in range(0, len(x), chunk):
            d = x[i : i + chunk, None, :] - self.means[None]  # (n, C, D)
            m = np.einsum("ncd,de,nce->nc", d, self.precision, d)
            out.append(m.min(1))
        return np.concatenate(out)


def fpr_at_tpr(in_scores: np.ndarray, out_scores: np.ndarray, tpr: float = 0.95) -> float:
    """Fraction of shifted samples *accepted* when the threshold keeps `tpr` of in-domain samples."""
    thr = np.quantile(in_scores, tpr)
    return float((out_scores <= thr).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-run", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    probe = a.probe_run
    psum = json.loads((probe / "summary.json").read_text())
    name = a.name or f"ood_{probe.name}"
    run = RunDir(name)
    run.enforce_clean_code()
    fdir = probe / "features"
    data_inputs = {
        f"features_{s}": file_fingerprint(fdir / f"{s}.npz", count_rows=False)
        for s in ("train", "val", "test", "plantdoc")
    }
    data_inputs["probe_data_json"] = file_fingerprint(probe / "data.json", count_rows=False)
    g = run.write_provenance({"args": {k: str(v) for k, v in vars(a).items()}, "probe_summary": psum}, data_inputs)
    log = run.logger
    log.info(f"commit={g['commit']} probe_run={probe} backbone={psum['backbone']}")

    feats = {}
    for s in ("train", "val", "test", "plantdoc"):
        d = np.load(fdir / f"{s}.npz")
        feats[s] = (torch.from_numpy(d["x"]).float(), torch.from_numpy(d["y"]).long())
    num_classes = int(max(int(y.max()) for _, y in feats.values()) + 1)
    num_classes = max(num_classes, 38)

    # 1. linear head, retrained on CPU exactly as in the probe (same wd, seed); MSP baseline
    t0 = time.time()
    mu, sd = feats["train"][0].mean(0), feats["train"][0].std(0) + 1e-6
    std = {k: (x - mu) / sd for k, (x, _) in feats.items()}
    head, _ = train_head(
        std["train"],
        feats["train"][1],
        std["val"],
        feats["val"][1],
        num_classes,
        psum["weight_decay"],
        a.epochs,
        torch.device("cpu"),
        1234,
    )
    with torch.no_grad():
        probs = {k: F.softmax(head(x) / psum["temperature"], 1) for k, x in std.items()}
    pred = {k: p.argmax(1).numpy() for k, p in probs.items()}
    correct = {k: (pred[k] == feats[k][1].numpy()).astype(float) for k in probs}
    pd_acc = float(correct["plantdoc"].mean())
    log.info(
        f"head retrained in {time.time() - t0:.0f}s: PlantDoc acc {pd_acc:.4f} "
        f"(probe reported {psum['plantdoc']['accuracy']:.4f})"
    )
    scores: dict[str, dict[str, np.ndarray]] = {"msp": {k: 1 - p.max(1).values.numpy() for k, p in probs.items()}}

    # 2. kNN on L2-normalized raw features
    t0 = time.time()
    scores["knn"] = {}
    sweep = {}
    for s in ("val", "test", "plantdoc"):
        ks = knn_scores(feats["train"][0], feats[s][0], K_SWEEP)
        scores["knn"][s] = ks[K_DEFAULT]
        sweep[s] = ks
    log.info(f"kNN scores in {time.time() - t0:.0f}s")

    # 3. Mahalanobis on raw features
    t0 = time.time()
    maha = Mahalanobis(feats["train"][0].numpy().astype(np.float64), feats["train"][1].numpy(), num_classes)
    scores["mahalanobis"] = {s: maha.score(feats[s][0].numpy().astype(np.float64)) for s in ("val", "test", "plantdoc")}
    log.info(f"Mahalanobis scores in {time.time() - t0:.0f}s")

    summary = {
        "probe_run": str(probe),
        "backbone": psum["backbone"],
        "k": K_DEFAULT,
        "plantdoc_acc_retrained_head": pd_acc,
        "methods": {},
    }
    for m, sc in scores.items():
        y_true = np.r_[np.zeros(len(sc["test"])), np.ones(len(sc["plantdoc"]))]
        thr = float(np.quantile(sc["val"], 0.95))  # operating point chosen on val only
        acc_pd = sc["plantdoc"] <= thr
        acc_te = sc["test"] <= thr
        r = {
            "auroc_test_vs_plantdoc": float(roc_auc_score(y_true, np.r_[sc["test"], sc["plantdoc"]])),
            "fpr@95tpr": fpr_at_tpr(sc["test"], sc["plantdoc"]),
            "threshold_from_val": thr,
            "test_kept": float(acc_te.mean()),
            "plantdoc_kept": float(acc_pd.mean()),
            "plantdoc_acc_on_kept": float(correct["plantdoc"][acc_pd].mean()) if acc_pd.any() else None,
            # within PlantDoc: does the score rank wrong predictions as less familiar?
            "plantdoc_auroc_error": float(roc_auc_score(1 - correct["plantdoc"], sc["plantdoc"])),
            "plantdoc_selective": selective_accuracy(-sc["plantdoc"], correct["plantdoc"]),
        }
        summary["methods"][m] = r
        log.info(
            f"[{m}] AUROC(test vs PlantDoc)={r['auroc_test_vs_plantdoc']:.4f} FPR@95TPR={r['fpr@95tpr']:.4f} "
            f"val-threshold keeps test {r['test_kept']:.3f} / PlantDoc {r['plantdoc_kept']:.3f} "
            f"| within PlantDoc: error-AUROC={r['plantdoc_auroc_error']:.3f} "
            f"acc@cov50={r['plantdoc_selective']['acc@cov50']:.4f} aurc={r['plantdoc_selective']['aurc']:.4f}"
        )
    summary["knn_k_sensitivity"] = {
        str(k): float(
            roc_auc_score(
                np.r_[np.zeros(len(sweep["test"][k])), np.ones(len(sweep["plantdoc"][k]))],
                np.r_[sweep["test"][k], sweep["plantdoc"][k]],
            )
        )
        for k in K_SWEEP
    }
    log.info(f"kNN AUROC by k (sensitivity only): {summary['knn_k_sensitivity']}")
    for s in ("test", "plantdoc"):
        run.append_jsonl(
            "scores.jsonl",
            [
                {
                    "set": s,
                    "i": i,
                    "label": int(feats[s][1][i]),
                    "pred": int(pred[s][i]),
                    "correct": bool(correct[s][i]),
                    **{m: float(scores[m][s][i]) for m in scores},
                }
                for i in range(len(feats[s][1]))
            ],
        )
    (run.path / "summary.json").write_text(json.dumps(summary, indent=2))
    (run.path / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log.info(f"wrote {run.path}")
    run.close()


if __name__ == "__main__":
    main()
