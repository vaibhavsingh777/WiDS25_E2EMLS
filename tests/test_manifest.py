import random
from collections import Counter, defaultdict

from PIL import Image

from plantdx.data.manifest import dhash, group_stratified_split


def _toy(n_classes=4, groups_per_class=40, seed=0):
    rng = random.Random(seed)
    labels, groups = [], []
    for c in range(n_classes):
        for g in range(groups_per_class):
            for _ in range(rng.randint(1, 3)):  # 1-3 duplicates per group
                labels.append(f"c{c}")
                groups.append(f"c{c}_g{g}")
    return labels, groups


def test_groups_never_straddle_splits():
    labels, groups = _toy()
    splits = group_stratified_split(labels, groups, seed=1)
    seen = defaultdict(set)
    for g, s in zip(groups, splits, strict=True):
        seen[g].add(s)
    assert all(len(v) == 1 for v in seen.values())


def test_every_class_in_every_split_and_fractions():
    labels, groups = _toy()
    splits = group_stratified_split(labels, groups, seed=1)
    for c in set(labels):
        cnt = Counter(s for lab, s in zip(labels, splits, strict=True) if lab == c)
        total = sum(cnt.values())
        assert set(cnt) == {"train", "val", "test"}
        assert 0.10 <= cnt["test"] / total <= 0.25
        assert 0.10 <= cnt["val"] / total <= 0.25


def test_split_is_deterministic():
    labels, groups = _toy()
    assert group_stratified_split(labels, groups, 7) == group_stratified_split(labels, groups, 7)
    assert group_stratified_split(labels, groups, 7) != group_stratified_split(labels, groups, 8)


def test_dhash_stable_under_reencode_and_resize(tmp_path):
    rng = random.Random(0)
    img = Image.new("RGB", (256, 256))
    img.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(256 * 256)])
    img = img.resize((32, 32)).resize((256, 256))  # smooth so the hash is meaningful
    a, b = tmp_path / "a.png", tmp_path / "b.jpg"
    img.save(a)
    img.resize((200, 200)).save(b, quality=85)
    ha, hb = int(dhash(str(a))[1], 16), int(dhash(str(b))[1], 16)
    assert (ha ^ hb).bit_count() <= 4  # near-identical, caught by near_duplicate_groups


def test_dhash_reports_corrupt_file(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"not an image")
    _, h, err = dhash(str(p))
    assert h is None and err


def test_near_duplicate_groups_match_bruteforce():
    from plantdx.data.manifest import near_duplicate_groups

    rng = random.Random(3)
    base = [rng.getrandbits(64) for _ in range(60)]
    hashes = []
    for b in base:  # each base plus 0-2 noisy copies (1-6 flipped bits)
        hashes.append(b)
        for _ in range(rng.randint(0, 2)):
            v = b
            for bit in rng.sample(range(64), rng.randint(1, 6)):
                v ^= 1 << bit
            hashes.append(v)
    hx = [f"{h:016x}" for h in hashes]
    gids, _ = near_duplicate_groups(hx, max_dist=4)
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if (hashes[i] ^ hashes[j]).bit_count() <= 4:
                assert gids[i] == gids[j]


def test_segmented_lookup_handles_missing_uuid_prefix(tmp_path):
    from plantdx.data.manifest import segmented_index, segmented_path

    color, seg = tmp_path / "color" / "Corn", tmp_path / "seg" / "Corn"
    color.mkdir(parents=True)
    seg.mkdir(parents=True)
    (color / "RS_Rust 1.JPG").touch()
    (color / "abc___RS_X 2.JPG").touch()
    (seg / "uuid1___RS_Rust 1_final_masked.jpg").touch()
    (seg / "abc___RS_X 2_final_masked.jpg").touch()
    idx = segmented_index(tmp_path / "seg")
    assert segmented_path(color / "RS_Rust 1.JPG", tmp_path / "color", idx).name.startswith("uuid1")
    assert segmented_path(color / "abc___RS_X 2.JPG", tmp_path / "color", idx).name.startswith("abc")


def test_augmentation_is_function_of_seed_epoch_idx(tmp_path):
    import torch

    from plantdx.data.dataset import ManifestDataset, train_transform

    Image.new("RGB", (64, 64), (30, 120, 40)).save(tmp_path / "a.png")
    rows = [{"path": "a.png", "label_idx": "0", "seg_path": ""}] * 3
    ds = ManifestDataset(rows, tmp_path, train_transform(32), seed=5)
    torch.manual_seed(0)
    a = ds[1][0]
    torch.manual_seed(999)  # global RNG must not matter
    assert torch.equal(a, ds[1][0])
    ds.set_epoch(1)
    assert not torch.equal(a, ds[1][0])


def test_field_scene_uses_a_deterministic_same_class_leaf(tmp_path, monkeypatch):
    import numpy as np
    from PIL import ImageDraw

    from plantdx.data import dataset

    monkeypatch.setattr(dataset, "random_background", lambda size, rng: Image.new("RGB", size))
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    rows = []
    for idx, color in enumerate(colors):
        original = Image.new("RGB", (96, 96))
        segmented = Image.new("RGB", original.size)
        bounds = (20, 20, 76, 76)
        ImageDraw.Draw(original).rectangle(bounds, fill=color)
        ImageDraw.Draw(segmented).rectangle(bounds, fill="white")
        original.save(tmp_path / f"{idx}.png")
        segmented.save(tmp_path / f"seg{idx}.png")
        rows.append({"path": f"{idx}.png", "label_idx": str(idx // 2), "seg_path": f"seg{idx}.png"})
    ds = dataset.ManifestDataset(rows, tmp_path, np.asarray, bg_replace_p=1, field_scene_p=1, seed=5)

    saw_donor = False
    for epoch in range(20):
        ds.set_epoch(epoch)
        scene, label, _ = ds[0]
        assert label == 0 and np.array_equal(scene, ds[0][0])
        assert not np.any(scene[:, :, 2])
        assert 0 < np.count_nonzero(scene[:, :, 0] == 255) < 57**2
        saw_donor |= bool(np.any(scene[:, :, 1] == 255))
    assert saw_donor
