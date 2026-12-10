"""Torch-free preprocessing for serving. Must match data.dataset.eval_transform exactly
(tested in tests/test_serving.py): resize shorter side to img_size*256/224 (bilinear,
antialiased), center crop, scale to [0,1], normalize, HWC->CHW."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 40_000_000  # reject decompression bombs before decoding


class BadImage(ValueError):
    pass


def decode(data: bytes) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > MAX_PIXELS:
            raise BadImage(f"image too large: {im.width}x{im.height}")
        im = ImageOps.exif_transpose(im)  # phone photos carry rotation in EXIF
        return im.convert("RGB")
    except BadImage:
        raise
    except Exception as e:
        raise BadImage(f"could not decode image: {type(e).__name__}") from e


def preprocess(im: Image.Image, img_size: int, mean, std) -> np.ndarray:
    short = int(img_size * 256 / 224)
    w, h = im.size
    if w <= h:
        nw, nh = short, int(short * h / w)
    else:
        nw, nh = int(short * w / h), short
    im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    left = int(round((nw - img_size) / 2.0))
    top = int(round((nh - img_size) / 2.0))
    im = im.crop((left, top, left + img_size, top + img_size))
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))
