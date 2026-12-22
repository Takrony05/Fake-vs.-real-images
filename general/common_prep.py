"""Shared image normalisation for the general-photo detector (train and inference)."""

from __future__ import annotations

import io

from PIL import Image

MODEL_NAME = "ViT-B-32"  # same frozen CLIP backbone as clip/ (Person 4)
PRETRAINED = "openai"


def normalise(im: Image.Image) -> Image.Image:
    """Short side to 256 (bicubic), then a JPEG q90 round trip, for every image."""
    im = im.convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
