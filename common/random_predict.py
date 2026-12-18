"""Random baseline predictor following the shared interface (seed 42)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def load_model(path: str | None = None) -> np.random.Generator:
    """Return a seeded random number generator (seed 42)."""
    return np.random.default_rng(42)


def predict(model: np.random.Generator, image: Image.Image) -> float:
    """Return a uniform random probability in [0, 1] that the image is FAKE."""
    return float(model.uniform(0.0, 1.0))


def predict_batch(
    model: np.random.Generator, images: list[Image.Image]
) -> np.ndarray:
    """Return an array of shape (N,) with uniform random probabilities in [0, 1]."""
    return model.uniform(0.0, 1.0, size=len(images)).astype(np.float64)
