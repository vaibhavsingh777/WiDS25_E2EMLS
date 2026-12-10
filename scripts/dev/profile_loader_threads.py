"""Debug: DataLoader throughput with and without 1-thread workers."""

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from plantdx.data.dataset import ManifestDataset, eval_transform, read_manifest


def one_thread(_):
    torch.set_num_threads(1)


def main() -> None:
    rows = read_manifest(Path("data/manifests/plantvillage_v2.csv"), split="val")[:1536]
    ds = ManifestDataset(rows, Path("data/raw"), eval_transform(224))
    for name, init in (("default threads", None), ("1 thread/worker", one_thread)):
        dl = DataLoader(ds, batch_size=128, num_workers=6, worker_init_fn=init)
        t0 = time.time()
        it = iter(dl)
        next(it)
        t1 = time.time()
        n = sum(len(b[0]) for b in it)
        print(f"{name}: first batch {t1 - t0:.1f}s, then {n / (time.time() - t1):.0f} img/s")


if __name__ == "__main__":
    main()
