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

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_FRACTIONS = {"test": 0.15, "val": 0.15}  # remainder -> train
NEAR_DUP_BITS = 4


def dhash(path: str, size: int = 8) -> tuple[str, str | None, str | None]:
    """Return (path, 16-hex-char difference hash, error)."""
    try:
        with Image.open(path) as im:
            im.draft("L", (size * 4, size * 4))
            px = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
        diff = (px[:, :-1] > px[:, 1:]).flatten()
        bits = 0
        for b in diff:
            bits = (bits << 1) | int(b)
        return path, f"{bits:016x}", None
    except Exception as e:  # unreadable/corrupt file: reported and dropped by caller
        return path, None, f"{type(e).__name__}: {e}"


def near_duplicate_groups(hashes: list[str], max_dist: int = 4) -> tuple[list[int], int]:
    """Union-find over dHashes within `max_dist` Hamming bits.

    Pigeonhole index: split the 64 bits into max_dist+1 chunks; two hashes within
    max_dist bits must agree exactly on at least one chunk, so we only compare
    hashes that share a chunk bucket. Returns (group id per hash, pairs compared).
    """
    n = len(hashes)
    ints = [int(h, 16) for h in hashes]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_chunks = max_dist + 1
    bounds = [round(64 * k / n_chunks) for k in range(n_chunks + 1)]
    compared = 0
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        mask = (1 << (hi - lo)) - 1
        buckets: dict[int, list[int]] = defaultdict(list)
        for i, v in enumerate(ints):
            buckets[(v >> lo) & mask].append(i)
        for members in buckets.values():
            for a_pos, a in enumerate(members):
                for b in members[a_pos + 1 :]:
                    compared += 1
                    if (ints[a] ^ ints[b]).bit_count() <= max_dist:
                        ra, rb = find(a), find(b)
                        if ra != rb:
                            parent[rb] = ra
    return [find(i) for i in range(n)], compared


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file())


def segmented_index(seg_root: Path) -> dict[tuple[str, str], Path]:
    """(class, key) -> segmented file. Keys: full stem, and the part after '<uuid>___'.

    Some colour folders (e.g. Corn common rust) dropped the uuid prefix that their
    segmented counterparts still carry, so both keys are indexed.
    """
    index: dict[tuple[str, str], Path] = {}
    ambiguous: set[tuple[str, str]] = set()
    for f in seg_root.rglob("*_final_masked.jpg"):
        stem = f.name[: -len("_final_masked.jpg")]
        keys = {stem}
        if "___" in stem:
            keys.add(stem.split("___", 1)[1])
        for k in keys:
            key = (f.parent.name, k)
            if key in index and index[key] != f:
                ambiguous.add(key)
            index[key] = f
    for key in ambiguous:  # never guess between two candidates
        index.pop(key, None)
    return index


def segmented_path(color_path: Path, color_root: Path, seg_index: dict[tuple[str, str], Path]) -> Path | None:
    cls, stem = color_path.parent.name, color_path.stem
    return seg_index.get((cls, stem)) or seg_index.get((cls, stem.split("___", 1)[-1]))


def group_stratified_split(labels: list[str], groups: list[str], seed: int) -> list[str]:
    """Assign each sample to train/val/test so that groups never straddle splits.

    Per class, shuffle the class's groups and fill test, then val, to their target
    fraction of that class; the rest goes to train. Every class with >= 3 groups
    gets at least one group in each split.
    """
    rng = random.Random(seed)
    group_label: dict[str, str] = {}
    group_size: dict[str, int] = defaultdict(int)
    for lab, g in zip(labels, groups, strict=True):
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

    seg_index = segmented_index(seg_root)
    rows = []
    for p_str, h, err in hashed:
        p = Path(p_str)
        if err:
            dropped.append({"dataset": "plantvillage", "path": str(p.relative_to(raw)), "reason": f"unreadable: {err}"})
            continue
        seg = segmented_path(p, color_root, seg_index)
        rows.append(
            {
                "path": str(p.relative_to(raw)),
                "label": p.parent.name,
                "dhash": h,
                "seg_path": str(seg.relative_to(raw)) if seg else "",
            }
        )
    report["steps"].append({"step": "drop_unreadable", "removed": len(paths) - len(rows), "remaining": len(rows)})

    # 2. near-duplicate groups (for leakage-free splitting) and label conflicts.
    #    Exact-hash duplicates with different labels = the same image filed under two
    #    classes: dropped. Near-duplicate groups spanning classes are kept (could be
    #    look-alike leaves) but kept together in one split, and reported.
    labels_by_exact: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        labels_by_exact[r["dhash"]].add(r["label"])
    conflict_hashes = {h for h, labs in labels_by_exact.items() if len(labs) > 1}
    kept = []
    for r in rows:
        if r["dhash"] in conflict_hashes:
            dropped.append(
                {
                    "dataset": "plantvillage",
                    "path": r["path"],
                    "reason": "identical dhash filed under multiple classes",
                    "dhash": r["dhash"],
                    "labels": sorted(labels_by_exact[r["dhash"]]),
                }
            )
        else:
            kept.append(r)
    report["steps"].append(
        {
            "step": "drop_exact_cross_class_duplicates",
            "removed": len(rows) - len(kept),
            "remaining": len(kept),
            "conflict_hashes": len(conflict_hashes),
        }
    )
    rows = kept
    gids, compared = near_duplicate_groups([r["dhash"] for r in rows], max_dist=NEAR_DUP_BITS)
    members: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(gids):
        members[g].append(i)
        rows[i]["group"] = f"g{g}"
    multi = [m for m in members.values() if len(m) > 1]
    cross = [m for m in multi if len({rows[i]["label"] for i in m}) > 1]
    report["near_duplicates"] = {
        "max_hamming_bits": NEAR_DUP_BITS,
        "pairs_compared": compared,
        "groups_with_duplicates": len(multi),
        "images_in_duplicate_groups": sum(len(m) for m in multi),
        "largest_group": max((len(m) for m in multi), default=1),
        "cross_class_groups": len(cross),
        "cross_class_examples": [sorted({rows[i]["label"] for i in m}) for m in cross[:10]],
    }

    # 3. split
    splits = group_stratified_split([r["label"] for r in rows], [r["group"] for r in rows], seed)
    cidx = {c: i for i, c in enumerate(classes)}
    for r, s in zip(rows, splits, strict=True):
        r["split"] = s
        r["label_idx"] = cidx[r["label"]]
    per_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        per_split[r["split"]][r["label"]] += 1
    report["split_counts"] = {s: sum(d.values()) for s, d in per_split.items()}
    report["per_class_split_counts"] = {c: {s: per_split[s][c] for s in ("train", "val", "test")} for c in classes}
    report["missing_segmented"] = sum(1 for r in rows if not r["seg_path"])
    write_csv(pv_csv, rows, ["path", "label", "label_idx", "split", "group", "dhash", "seg_path"])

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
            dropped.append(
                {"dataset": "plantdoc", "path": str(p.relative_to(raw)), "reason": f"unmapped class {pd_label}"}
            )
            continue
        pd_rows.append(
            {
                "path": str(p.relative_to(raw)),
                "plantdoc_label": pd_label,
                "label": mapping[pd_label],
                "label_idx": cidx[mapping[pd_label]],
                "source_split": p.parent.parent.name,
                "dhash": h,
            }
        )
    report["plantdoc"] = {"scanned": len(pd_paths), "kept": len(pd_rows), "mapped_classes": len(set(mapping.values()))}
    write_csv(
        out / f"plantdoc_{version}.csv",
        pd_rows,
        ["path", "plantdoc_label", "label", "label_idx", "source_split", "dhash"],
    )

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
