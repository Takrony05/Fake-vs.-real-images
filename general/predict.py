"""Shared prediction interface for our general-photo detector (frozen CLIP features + our classifier)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "clip", ROOT / "general"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from common_prep import normalise  # noqa: E402
from embed import embed_pil_images, get_encoder  # noqa: E402


def load_model(path: str | None = None) -> dict[str, Any]:
    from pack_model import unpack  # the Drive copy is packed to stay small

    card = unpack(joblib.load(path or ROOT / "models" / "general_clip.joblib"))
    return {"card": card, "encoder": get_encoder(card["model_name"], card["pretrained"])}


def predict_batch(bundle: dict[str, Any], images: list[Image.Image]) -> np.ndarray:
    feats = embed_pil_images(bundle["encoder"], [normalise(im) for im in images])
    card = bundle["card"]
    if card["type"] == "sklearn":
        return card["clf"].predict_proba(feats)[:, 1]
    z = feats @ card["coef"] + card["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def predict(bundle: dict[str, Any], image: Image.Image) -> float:
    return float(predict_batch(bundle, [image])[0])
