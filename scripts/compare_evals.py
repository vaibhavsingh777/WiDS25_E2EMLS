"""Compare eval runs side by side (refuses to compare runs evaluated on different data).

uv run python scripts/compare_evals.py runs/<eval_a> runs/<eval_b> [--per-class]
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def load(d: Path) -> dict:
    s = json.loads((d / "summary.json").read_text())
    data = json.loads((d / "data.json").read_text())
    s["_data"] = {k: v["sha256"] for k, v in data.items() if k != "checkpoint"}
    s["_dir"] = d.name
    return s


def confusions(d: Path, name: str, k: int = 8) -> list:
    c = Counter()
    with open(d / f"predictions_{name}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if not r["correct"]:
                c[(r["label"], r["pred"])] += 1
    return c.most_common(k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--per-class", action="store_true")
    a = ap.parse_args()
    runs = [load(d) for d in a.dirs]
    ref = runs[0]["_data"]
    for r in runs[1:]:
        if r["_data"] != ref:
            raise SystemExit(f"{r['_dir']} was evaluated on different data than {runs[0]['_dir']}: not comparable")
    keys = ["accuracy", "macro_f1", "worst_class_recall", "ece", "ece_calibrated", "acc@cov50", "aurc"]
    print(f"{'run':55s} {'set':9s} " + " ".join(f"{k:>12s}" for k in keys) + f" {'restr_acc':>10s} {'T':>6s}")
    for r in runs:
        for s in ("test", "plantdoc"):
            v = r[s]
            row = " ".join(f"{v[k]:12.4f}" for k in keys)
            ra = v.get("restricted", {}).get("accuracy")
            ra_s = f"{ra:10.4f}" if ra is not None else " " * 10
            print(f"{r['_dir'][:55]:55s} {s:9s} {row} {ra_s} {r['temperature']:6.3f}")
    if a.per_class:
        classes = json.loads(Path("data/manifests/classes_v2.json").read_text())
        pd = runs[0]["plantdoc"]["per_class_recall"]
        print("\nPlantDoc recall per class: " + " | ".join(r["_dir"][-20:] for r in runs))
        for c in sorted(pd, key=lambda c: pd[c]):
            print(f"  {classes[int(c)]:55s} " + " ".join(f"{r['plantdoc']['per_class_recall'][c]:.2f}" for r in runs))
        for d in a.dirs:
            print(f"\nTop PlantDoc confusions ({d.name}):")
            for (t, p), n in confusions(d, "plantdoc"):
                print(f"  {n:4d}  {t}  ->  {p}")


if __name__ == "__main__":
    main()
