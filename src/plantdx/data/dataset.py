"""Manifest-backed datasets, transforms and background-replacement augmentation."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_manifest(path: Path, split: str | None = None) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        rows = [r for r in rows if r.get("split") == split]
    return rows


# --- background replacement ------------------------------------------------------


def leaf_mask(segmented: Image.Image, threshold: int = 18) -> Image.Image:
    """Alpha mask from a PlantVillage '_final_masked' image (leaf on black)."""
    arr = np.asarray(segmented.convert("RGB"), dtype=np.uint8)
    mask = (arr.max(axis=2) > threshold).astype(np.uint8) * 255
    return Image.fromarray(mask, "L").filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1.5))


def random_background(size: tuple[int, int], rng: random.Random) -> Image.Image:
    """Procedural clutter: soil/sky/foliage-ish colours, gradients, noise, blobs.

    No real photos are used, so nothing from the PlantDoc test domain leaks in.
    """
    w, h = size
    palette = [
        (110, 85, 60),
        (90, 70, 50),
        (150, 130, 100),
        (60, 90, 50),
        (40, 70, 35),
        (170, 190, 210),
        (200, 200, 195),
        (80, 80, 80),
        (120, 140, 90),
        (35, 35, 30),
    ]
    c1 = np.array(rng.choice(palette), dtype=np.float32)
    c2 = np.array(rng.choice(palette), dtype=np.float32)
    t = np.linspace(0, 1, h if rng.random() < 0.5 else w, dtype=np.float32)
    grad = c1[None, :] * (1 - t[:, None]) + c2[None, :] * t[:, None]
    img = np.repeat(grad[:, None, :], w, axis=1) if grad.shape[0] == h else np.repeat(grad[None, :, :], h, axis=0)
    np_rng = np.random.default_rng(rng.randrange(1 << 31))
    for _ in range(rng.randint(3, 12)):  # soft blobs (leaves/stones out of focus)
        cx, cy = np_rng.uniform(0, w), np_rng.uniform(0, h)
        r = np_rng.uniform(0.05, 0.35) * max(w, h)
        yy, xx = np.ogrid[:h, :w]
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))[..., None]
        img = img * (1 - 0.6 * blob) + np.array(rng.choice(palette), dtype=np.float32) * 0.6 * blob
    img += np_rng.normal(0, rng.uniform(3, 20), img.shape).astype(np.float32)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    return out.filter(ImageFilter.GaussianBlur(rng.uniform(0, 3)))


def replace_background(color: Image.Image, segmented: Image.Image, rng: random.Random) -> Image.Image:
    mask = leaf_mask(segmented).resize(color.size)
    bg = random_background(color.size, rng)
    return Image.composite(color, bg, mask)


def leaf_cutout(color: Image.Image, segmented: Image.Image) -> Image.Image | None:
    mask = leaf_mask(segmented).resize(color.size)
    bounds = mask.getbbox()
    if bounds is None:
        return None
    leaf = color.crop(bounds)
    leaf.putalpha(mask.crop(bounds))
    return leaf


def paste_leaf(scene: Image.Image, leaf: Image.Image, scale: float, center: tuple[float, float]) -> None:
    width, height = scene.size
    leaf = ImageOps.contain(
        leaf, (max(1, round(scale * width)), max(1, round(scale * height))), Image.Resampling.LANCZOS
    )
    x = round(center[0] * width - leaf.width / 2)
    y = round(center[1] * height - leaf.height / 2)
    scene.paste(leaf, (x, y), leaf)


# --- transforms --------------------------------------------------------------------


def train_transform(img_size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> Callable:
    return T.Compose(
        [
            T.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(0.3, 0.3, 0.3, 0.03),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def eval_transform(img_size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> Callable:
    return T.Compose(
        [
            T.Resize(int(img_size * 256 / 224)),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


# --- dataset -----------------------------------------------------------------------


class ManifestDataset(Dataset):
    """Rows from a manifest CSV. Returns (image_tensor, label_idx, row_index).

    A file that fails to load raises with its path: data errors are never skipped silently.
    """

    def __init__(
        self,
        rows: list[dict[str, str]],
        raw_root: Path,
        transform: Callable,
        bg_replace_p: float = 0.0,
        seed: int = 0,
        *,
        field_scene_p: float = 0.0,
    ):
        if not 0 <= field_scene_p <= 1:
            raise ValueError("field_scene_p must be between 0 and 1")
        self.rows = rows
        self.raw_root = Path(raw_root)
        self.transform = transform
        self.bg_replace_p = bg_replace_p
        self.field_scene_p = field_scene_p
        self.seed = seed
        self.epoch = 0
        self.segmented_by_label: dict[str, list[int]] = defaultdict(list)
        if field_scene_p > 0:
            for idx, row in enumerate(rows):
                if row.get("seg_path"):
                    self.segmented_by_label[row["label_idx"]].append(idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def load_image(self, idx: int) -> Image.Image:
        r = self.rows[idx]
        path = self.raw_root / r["path"]
        try:
            img = Image.open(path).convert("RGB")
            if self.bg_replace_p > 0 and r.get("seg_path"):
                rng = random.Random(self.sample_seed(idx))
                if rng.random() < self.bg_replace_p:
                    seg = Image.open(self.raw_root / r["seg_path"]).convert("RGB")
                    if self.field_scene_p > 0:
                        scene_rng = random.Random(f"field_scene:{self.sample_seed(idx)}")
                        if scene_rng.random() < self.field_scene_p:
                            scene = self.field_scene(idx, img, seg, scene_rng)
                            if scene is not None:
                                return scene
                    img = replace_background(img, seg, rng)
        except Exception as e:
            raise RuntimeError(f"failed to load sample {idx} ({path}): {e}") from e
        return img

    def field_scene(
        self, idx: int, color: Image.Image, segmented: Image.Image, rng: random.Random
    ) -> Image.Image | None:
        primary = leaf_cutout(color, segmented)
        if primary is None:
            return None
        scene = random_background(color.size, rng)
        center = (0.5, 0.5)
        if rng.random() < 0.5:
            donor_idx = rng.choice(self.segmented_by_label[self.rows[idx]["label_idx"]])
            if donor_idx != idx:
                donor = self.rows[donor_idx]
                with Image.open(self.raw_root / donor["path"]) as donor_color:
                    with Image.open(self.raw_root / donor["seg_path"]) as donor_segmented:
                        secondary = leaf_cutout(donor_color.convert("RGB"), donor_segmented)
                if secondary is not None:
                    paste_leaf(scene, secondary, rng.uniform(0.25, 0.45), (0.69, 0.53))
                    center = (0.36, 0.47)
        paste_leaf(scene, primary, rng.uniform(0.35, 0.65), center)
        return scene

    def sample_seed(self, idx: int) -> int:
        return hash((self.seed, self.epoch, idx)) % 2**63

    def __getitem__(self, idx: int):
        img = self.load_image(idx)
        # Augmentation is a pure function of (seed, epoch, idx): identical across worker
        # counts and across kill/resume. fork_rng keeps the caller's global RNG untouched.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.sample_seed(idx))
            x = self.transform(img)
        return x, int(self.rows[idx]["label_idx"]), idx


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
