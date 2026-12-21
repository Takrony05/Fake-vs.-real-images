"""Shared prediction interface for Person 4's CLIP detectors (Ojha et al.).

Implements the shared ``load_model / predict / predict_batch`` API. One file
serves both methods because ``common/evaluate.py`` passes only ``--model-path``:

* ``models/clip_linear.joblib`` -> linear probe  (``--method clip_linear``)
* ``models/clip_knn.joblib``    -> kNN classifier (``--method clip_knn``)

The saved file decides which classifier is built (model card ``type`` field).
With no path, the linear probe is loaded. Image features are always computed
with ``embed.embed_pil_images``, the same function used to build the cache.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import joblib

from clip_utils import REPO_ROOT
from embed import DEFAULT_MODEL_NAME, DEFAULT_PRETRAINED, embed_pil_images, get_encoder
from feature_transform import apply_feature_transform
from knn import predict_proba as knn_predict_proba
from knn import sigmoid

DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "clip_linear.joblib"


def load_model(path: str | None = None) -> dict[str, Any]:
    """Load a saved classifier (linear probe or kNN) and its frozen CLIP encoder."""
    model_path = Path(path) if path is not None else DEFAULT_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"CLIP classifier not found: {model_path}. Build it with clip/fit_linear.py (or clip/fit_knn.py) "
            "or pass --model-path models/clip_knn.joblib."
        )

    card = joblib.load(model_path)
    if not isinstance(card, dict) or card.get("type") not in {"linear", "knn"}:
        raise ValueError(f"Unsupported model card in {model_path} (expected dict with type linear|knn)")
    if card.get("feature_norm", "l2") != "l2":
        raise ValueError(f"Model card {model_path} expects feature_norm={card.get('feature_norm')!r}, expected 'l2'")

    model_name = str(card.get("model_name", DEFAULT_MODEL_NAME))
    pretrained = str(card.get("pretrained", DEFAULT_PRETRAINED))
    encoder = get_encoder(model_name, pretrained)

    expected_dim = int(card.get("embed_dim", encoder["embed_dim"]))
    if expected_dim != int(encoder["embed_dim"]):
        raise ValueError(
            f"Embedding dim mismatch for {model_path}: card expects {expected_dim}, "
            f"{model_name}/{pretrained} produces {encoder['embed_dim']}"
        )

    return {"classifier": card, "classifier_path": str(model_path), "encoder": encoder}


def predict(model: dict[str, Any], image: Image.Image) -> float:
    """Return probability that the image is FAKE, in [0, 1]."""
    probs = predict_batch(model, [image])
    return float(probs[0])


def predict_batch(model: dict[str, Any], images: list[Image.Image]) -> np.ndarray:
    """Return an array of shape (N,) with probabilities of FAKE."""
    if not images:
        return np.empty((0,), dtype=np.float64)

    feats = embed_pil_images(model["encoder"], images)
    clf: dict[str, Any] = model["classifier"]

    if clf["type"] == "linear":
        feats_t = apply_feature_transform(clf, feats)
        coef = np.asarray(clf["coef"], dtype=np.float32).reshape(-1)
        logits = feats_t @ coef + np.float32(clf["intercept"])
        return sigmoid(logits.astype(np.float64))
    if clf["type"] == "knn":
        return knn_predict_proba(clf, feats)
    raise ValueError(f"Unknown classifier type: {clf['type']!r}")
