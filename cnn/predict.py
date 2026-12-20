"""Shared prediction interface for the CIFAKE CNN model (Person 3).

Exposes:
    load_model(path: str | None = None)
    predict(model, image: Image.Image) -> float
    predict_batch(model, images: list[Image.Image]) -> np.ndarray

Label convention: 0 = REAL, 1 = FAKE. Returned probability is P(FAKE) in [0, 1].
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cnn.dataset import preprocess_pil_image  # noqa: E402
from cnn.model import CifakeCNN  # noqa: E402

DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "cnn.pt"


def load_model(path: str | None = None) -> dict[str, Any]:
    """Load trained CifakeCNN weights and return a model bundle dictionary."""
    weights_path = Path(path) if path is not None else DEFAULT_MODEL_PATH
    if not weights_path.exists():
        raise FileNotFoundError(
            f"CNN checkpoint not found at: {weights_path}. "
            "Train it with `python cnn/train.py` or pass --model-path."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)

    dropout = 0.5
    img_size = 32
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        dropout = float(checkpoint.get("dropout", 0.5))
        img_size = int(checkpoint.get("img_size", 32))
    else:
        state_dict = checkpoint

    net = CifakeCNN(dropout=dropout)
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()

    return {
        "net": net,
        "device": device,
        "img_size": img_size,
        "weights_path": str(weights_path),
    }


def predict(model: dict[str, Any], image: Image.Image) -> float:
    """Return probability that a single PIL image is FAKE, in [0, 1]."""
    probs = predict_batch(model, [image])
    return float(probs[0])


def predict_batch(model: dict[str, Any], images: list[Image.Image]) -> np.ndarray:
    """Return a 1D NumPy array of shape (N,) with probabilities of FAKE."""
    if not images:
        return np.empty((0,), dtype=np.float64)

    net: CifakeCNN = model["net"]
    device: torch.device = model["device"]
    img_size: int = model["img_size"]

    batch = np.stack([preprocess_pil_image(img, img_size=img_size) for img in images], axis=0)
    tensor = torch.from_numpy(batch).to(device)

    with torch.no_grad():
        logits = net(tensor)
        probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)

    return probs.reshape(-1)
