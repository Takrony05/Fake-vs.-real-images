"""Shared prediction interface for Wang-style ResNet-50 models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "resnet50_aug.pt"


def _build_resnet50() -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def load_model(path: str | None = None) -> dict[str, Any]:
    """Load ResNet-50 checkpoint and return model, device, and preprocessing transform."""
    weights_path = Path(path) if path is not None else DEFAULT_WEIGHTS
    if not weights_path.exists():
        raise FileNotFoundError(f"ResNet-50 weights not found: {weights_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)

    img_size = int(ckpt.get("img_size", 64))
    net = _build_resnet50()
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return {"model": net, "device": device, "transform": transform}


def predict(model: dict[str, Any], image: Image.Image) -> float:
    """Return probability that the image is FAKE, in [0, 1]."""
    probs = predict_batch(model, [image])
    return float(probs[0])


def predict_batch(model: dict[str, Any], images: list[Image.Image]) -> np.ndarray:
    """Return an array of shape (N,) with probabilities of FAKE."""
    if not images:
        return np.empty((0,), dtype=np.float64)

    net: nn.Module = model["model"]
    device: torch.device = model["device"]
    transform = model["transform"]

    tensors = torch.stack([transform(img.convert("RGB")) for img in images]).to(device)
    with torch.no_grad():
        logits = net(tensors).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    return probs
