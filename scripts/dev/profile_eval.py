"""Profile eval: dataloader alone vs model alone (debug utility)."""

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from plantdx.data.dataset import ManifestDataset, eval_transform, read_manifest
from plantdx.models import build_model


def main() -> None:
    rows = read_manifest(Path("data/manifests/plantvillage_v2.csv"), split="val")[:768]
    ds = ManifestDataset(rows, Path("data/raw"), eval_transform(224))
    t = time.time()
    for i in range(64):
        ds[i]
    print(f"single-process getitem: {64 / (time.time() - t):.0f} img/s")
    dl = DataLoader(ds, batch_size=128, num_workers=6)
    t = time.time()
    n = sum(len(b[0]) for b in dl)
    print(f"loader bs=128 nw=6: {n / (time.time() - t):.0f} img/s (incl. worker startup)")
    m = build_model("mobilenetv3_large_100.ra_in1k", 38, pretrained=False).to("mps").eval()
    x = torch.randn(128, 3, 224, 224, device="mps")
    with torch.no_grad():
        m(x)
        torch.mps.synchronize()
        t = time.time()
        for _ in range(5):
            m(x)
        torch.mps.synchronize()
    print(f"model bs=128: {5 * 128 / (time.time() - t):.0f} img/s")


if __name__ == "__main__":
    main()
