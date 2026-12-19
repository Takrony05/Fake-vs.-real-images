"""Shared predict interface for the handcrafted methods (handcrafted_lgbm, handcrafted_svm).

Each saved model (models/handcrafted_<kind>.joblib) is a dict with the fitted
classifier and the FeatureConfig it was trained with, so predict() always uses
the same HOG/LBP/DCT settings as training.

    model = load_model("models/handcrafted_lgbm.joblib")   # or handcrafted_svm.joblib
    p_fake = predict(model, Image.open("img.jpg"))
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hc_features import FeatureConfig, extract_features  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "handcrafted_lgbm.joblib"


def load_model(path: str | None = None) -> dict:
    """Load a saved handcrafted model bundle (defaults to models/handcrafted_lgbm.joblib)."""
    bundle = joblib.load(Path(path) if path else DEFAULT_MODEL_PATH)
    bundle["config"] = FeatureConfig(**bundle["feature_config"])
    return bundle


def predict_batch(model: dict, images: list[Image.Image]) -> np.ndarray:
    """Return an array of shape (N,) with probabilities that each image is FAKE."""
    if not images:
        return np.zeros(0, dtype=np.float64)
    X = np.stack([extract_features(img, model["config"]) for img in images])
    return model["classifier"].predict_proba(X)[:, 1].astype(np.float64)


def predict(model: dict, image: Image.Image) -> float:
    """Return the probability that the image is FAKE, in [0, 1]."""
    return float(predict_batch(model, [image])[0])
