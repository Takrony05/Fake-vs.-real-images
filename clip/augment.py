"""Deterministic image augmentations for the CLIP probe (blur / JPEG).

The extra training views follow the Wang/Ojha recipe: random Gaussian blur and
JPEG compression applied before the frozen CLIP encoder during probe training.
Each row's augmentation parameters are derived from (seed, row_index), so
extraction can stop and resume across shards without changing the parameters.
"""

from __future__ import annotations

import io
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

AugmentKind = Literal["none", "blur", "jpeg", "mix"]
AUGMENT_CHOICES = ("none", "blur", "jpeg", "mix")


def sample_augmentation(index: int, kind: AugmentKind = "mix", seed: int = 42) -> tuple[str, float]:
    """Return (augmentation type, parameter) for training row ``index``.

    For ``mix``, half the rows get Gaussian blur (radius uniform in [0.4, 1.5])
    and half get JPEG compression (quality uniform integer in [40, 90]).
    For ``blur`` or ``jpeg`` the same distributions are used without mixing.
    """
    if kind not in AUGMENT_CHOICES:
        raise ValueError(f"Unknown augmentation kind {kind!r}; expected one of {AUGMENT_CHOICES}")
    if kind == "none":
        return "none", 0.0

    rng = np.random.default_rng([int(seed), int(index)])
    chosen = kind
    if kind == "mix":
        chosen = "blur" if rng.random() < 0.5 else "jpeg"
    if chosen == "blur":
        radius = float(rng.uniform(0.4, 1.5))
        return "blur", round(radius, 4)
    quality = int(rng.integers(40, 91))
    return "jpeg", float(quality)


def apply_augmentation(image: Image.Image, aug_type: str, param: float) -> Image.Image:
    """Apply one already-sampled augmentation to a PIL RGB image."""
    image = image.convert("RGB")
    if aug_type == "none":
        return image
    if aug_type == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=float(param)))
    if aug_type == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(param))
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()
    raise ValueError(f"Unknown augmentation type: {aug_type!r}")


def augment_image(image: Image.Image, index: int, kind: AugmentKind = "mix", seed: int = 42) -> Image.Image:
    """Apply the deterministic training augmentation for row ``index``."""
    aug_type, param = sample_augmentation(index, kind, seed)
    return apply_augmentation(image, aug_type, param)
