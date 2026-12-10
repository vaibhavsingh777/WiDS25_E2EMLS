"""Build versioned, leakage-checked manifests for PlantVillage and PlantDoc.

PlantVillage is split 70/15/15, stratified by class, with *groups* defined by an
exact 64-bit difference hash (dHash): re-encoded/resized copies of the same image
share a hash and therefore always land in the same split. Hash groups that span
more than one class are label conflicts and are dropped (and reported).

PlantDoc is never trained on. It is the out-of-distribution "field" test set,
mapped onto PlantVillage classes via configs/plantdoc_to_plantvillage.json.

Usage:
    uv run python -m plantdx.data.manifest --raw data/raw --out data/manifests --version v1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_FRACTIONS = {"test": 0.15, "val": 0.15}  # remainder -> train


def dhash(path: str, size: int = 8) -> tuple[str, str | None, str | None]:
    """Return (path, 16-hex-char difference hash, error)."""
    try:
        with Image.open(path) as im:
            im.draft("L", (size * 4, size * 4))
            im = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
            px = list(im.getdata())
        bits = 0
        for row in range(size):
            for col in range(size):
                left = px[row * (size + 1) + col]
                right = px[row * (size + 1) + col + 1]
                bits = (bits << 1) | int(left > right)
        return path, f"{bits:016x}", None
    except Exception as e:  # unreadable/corrupt file: reported and dropped by caller
        return path, None, f"{type(e).__name__}: {e}"


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file())


def segmented_path(color_path: Path, color_root: Path, seg_root: Path) -> Path | None:
    rel = color_path.relative_to(color_root)
    cand = seg_root / rel.parent / f"{rel.stem}_final_masked.jpg"
    return cand if cand.exists() else None


def group_stratified_split(labels: list[str], groups: list[str], seed: int) -> list[str]:
    """Assign each sample to train/val/test so that groups never straddle splits.

    Per class, shuffle the class's groups and fill test, then val, to their target
    fraction of that class; the rest goes to train. Every class with >= 3 groups
    gets at least one group in each split.
    """
    rng = random.Random(seed)
    group_label: dict[str, str] = {}
    group_size: dict[str, int] = defaultdict(int)
    for lab, g in zip(labels, groups):
        group_label[g] = lab
        group_size[g] += 1
    by_class: dict[str, list[str]] = defaultdict(list)
    for g, lab in group_label.items():
        by_class[lab].append(g)

    group_split: dict[str, str] = {}
    for lab in sorted(by_class):
        gs = sorted(by_class[lab])
        rng.shuffle(gs)
        total = sum(group_size[g] for g in gs)
        i = 0
        for split, frac in SPLIT_FRACTIONS.items():
            target = frac * total
            taken = 0
            while i < len(gs) and (taken < target or taken == 0) and len(gs) - i > 1:
                group_split[gs[i]] = split
                taken += group_size[gs[i]]
                i += 1
        for g in gs[i:]:
            group_split[g] = "train"
    return [group_split[g] for g in groups]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def build(raw: Path, out: Path, version: str, seed: int, mapping_path: Path, workers: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    pv_csv = out / f"plantvillage_{version}.csv"
    if pv_csv.exists():
        raise FileExistsError(f"{pv_csv} exists; manifests are immutable. Pick a new --version.")

    color_root = raw / "PlantVillage" / "raw" / "color"
    seg_root = raw / "PlantVillage" / "raw" / "segmented"
    classes = sorted(d.name for d in color_root.iterdir() if d.is_dir())
    report: dict = {"version": version, "seed": seed, "num_classes": len(classes), "steps": []}
    dropped: list[dict] = []

    # 1. scan + hash PlantVillage
    paths = list_images(color_root)
    report["steps"].append({"step": "scan_plantvillage", "count": len(paths)})
    with ProcessPoolExecutor(max_workers=workers) as ex:
        hashed = list(ex.map(dhash, [str(p) for p in paths], chunksize=256))

    rows = []
    for p_str, h, err in hashed:
        p = Path(p_str)
        if err:
            dropped.append({"dataset": "plantvillage", "path": str(p.relative_to(raw)), "reason": f"unreadable: {err}"})
            continue
        seg = segmented_path(p, color_root, seg_root)
        rows.append({
            "path": str(p.relative_to(raw)),
            "label": p.parent.name,
            "dhash": h,
            "seg_path": str(seg.relative_to(raw)) if seg else "",
        })
    report["steps"].append({"step": "drop_unreadable", "removed": len(paths) - len(rows), "remaining": len(rows)})

    # 2. duplicate groups and cross-class conflicts
    labels_by_hash: dict[str, set[str]] = defaultdict(set)
    count_by_hash: dict[str, int] = defaultdict(int)
    for r in rows:
        labels_by_hash[r["dhash"]].add(r["label"])
        count_by_hash[r["dhash"]] += 1
    conflict_hashes = {h for h, labs in labels_by_hash.items() if len(labs) > 1}
    kept = []
    for r in rows:
        if r["dhash"] in conflict_hashes:
            dropped.append({"dataset": "plantvillage", "path": r["path"], "reason": "dhash group spans multiple classes",
                            "dhash": r["dhash"], "labels": sorted(labels_by_hash[r["dhash"]])})
        else:
            kept.append(r)
    dup_groups = sum(1 for h, c in count_by_hash.items() if c > 1 and h not in conflict_hashes)
    dup_images = sum(c for h, c in count_by_hash.items() if c > 1 and h not in conflict_hashes)
    report["steps"].append({
        "step": "drop_cross_class_duplicates", "removed": len(rows) - len(kept), "remaining": len(kept),
        "conflict_groups": len(conflict_hashes),
    })
    report["within_class_duplicate_groups"] = dup_groups
    report["within_class_duplicate_images"] = dup_images
    rows = kept

    # 3. split
    splits = group_stratified_split([r["label"] for r in rows], [r["dhash"] for r in rows], seed)
    cidx = {c: i for i, c in enumerate(classes)}
    for r, s in zip(rows, splits):
        r["split"] = s
        r["label_idx"] = cidx[r["label"]]
    per_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        per_split[r["split"]][r["label"]] += 1
    report["split_counts"] = {s: sum(d.values()) for s, d in per_split.items()}
    report["per_class_split_counts"] = {c: {s: per_split[s][c] for s in ("train", "val", "test")} for c in classes}
    report["missing_segmented"] = sum(1 for r in rows if not r["seg_path"])
    write_csv(pv_csv, rows, ["path", "label", "label_idx", "split", "dhash", "seg_path"])

    # 4. PlantDoc (external OOD test)
    mapping = {k: v for k, v in json.loads(mapping_path.read_text()).items() if not k.startswith("_")}
    bad = sorted(v for v in mapping.values() if v not in cidx)
    if bad:
        raise ValueError(f"Mapping targets not found among PlantVillage classes: {bad}")
    pd_root = raw / "PlantDoc"
    pd_rows = []
    pd_paths = [p for sub in ("train", "test") for p in list_images(pd_root / sub)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pd_hashed = list(ex.map(dhash, [str(p) for p in pd_paths], chunksize=64))
    for p_str, h, err in pd_hashed:
        p = Path(p_str)
        pd_label = p.parent.name
        if err:
            dropped.append({"dataset": "plantdoc", "path": str(p.relative_to(raw)), "reason": f"unreadable: {err}"})
            continue
        if pd_label not in mapping:
            dropped.append({"dataset": "plantdoc", "path": str(p.relative_to(raw)), "reason": f"unmapped class {pd_label}"})
            continue
        pd_rows.append({
            "path": str(p.relative_to(raw)), "plantdoc_label": pd_label, "label": mapping[pd_label],
            "label_idx": cidx[mapping[pd_label]], "source_split": p.parent.parent.name, "dhash": h,
        })
    report["plantdoc"] = {"scanned": len(pd_paths), "kept": len(pd_rows),
                          "mapped_classes": len(set(mapping.values()))}
    write_csv(out / f"plantdoc_{version}.csv", pd_rows,
              ["path", "plantdoc_label", "label", "label_idx", "source_split", "dhash"])

    (out / f"classes_{version}.json").write_text(json.dumps(classes, indent=2))
    with open(out / f"dropped_{version}.jsonl", "w") as f:
        for d in dropped:
            f.write(json.dumps(d) + "\n")
    report["dropped_total"] = len(dropped)
    (out / f"build_report_{version}.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/manifests"))
    ap.add_argument("--version", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--mapping", type=Path, default=Path("configs/plantdoc_to_plantvillage.json"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rep = build(a.raw, a.out, a.version, a.seed, a.mapping, a.workers)
    summary = {k: v for k, v in rep.items() if k != "per_class_split_counts"}
    print(json.dumps(summary, indent=2))
    pv_total = sum(rep["split_counts"].values())
    pv_dropped = sum(s.get("removed", 0) for s in rep["steps"])
    if pv_dropped > 0.01 * (pv_total + pv_dropped):
        print(f"WARNING: dropped {pv_dropped} PlantVillage images (>1%). See dropped_{a.version}.jsonl")


if __name__ == "__main__":
    main()
