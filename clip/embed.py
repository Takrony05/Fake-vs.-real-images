"""Shared CLIP encoder for Person 4 (Ojha et al.: frozen CLIP features).

Every embedding, whether cached by `extract_embeddings.py` or computed live by
`predict.py`, goes through `embed_pil_images`. That keeps the preprocessing at
inference identical to the preprocessing used to build the cache.

Input images are 32x32. open_clip's evaluation transform upscales them to the
model's input size (224x224 for ViT-L-14 and ViT-B-32) before normalisation.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

DEFAULT_MODEL_NAME = "ViT-L-14"
DEFAULT_PRETRAINED = "openai"
EMBED_BATCH_SIZE = 256

# Loaded encoders keyed by (model_name, pretrained, device). Pure cache: avoids
# reloading CLIP weights when the same process scores several batches/models.
_ENCODER_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}


def _use_half(device: torch.device) -> bool:
    """Use fp16 on CUDA only when explicitly requested via CLIP_HALF=1.

    fp32 is the default because it is faster on some consumer GPUs (e.g. the
    GTX 1650: fp32 ~8.8 img/s vs fp16 ~2.1 img/s for ViT-L-14) and keeps the
    cached features identical to the inference path.
    """
    return device.type == "cuda" and os.environ.get("CLIP_HALF", "0") == "1"


def load_encoder(
    model_name: str = DEFAULT_MODEL_NAME,
    pretrained: str = DEFAULT_PRETRAINED,
    device: str | None = None,
) -> dict[str, Any]:
    """Load a frozen open_clip image encoder plus its evaluation preprocessing."""
    import open_clip

    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(resolved_device).eval()
    use_half = _use_half(resolved_device)
    if use_half:
        model = model.half()

    return {
        "model": model,
        "preprocess": preprocess,
        "device": resolved_device,
        "use_half": use_half,
        "embed_dim": int(model.visual.output_dim),
        "model_name": model_name,
        "pretrained": pretrained,
    }


def get_encoder(
    model_name: str = DEFAULT_MODEL_NAME,
    pretrained: str = DEFAULT_PRETRAINED,
    device: str | None = None,
) -> dict[str, Any]:
    """Return a cached encoder from `load_encoder` (loads it on first use)."""
    key = (model_name, pretrained, device or "auto")
    if key not in _ENCODER_CACHE:
        _ENCODER_CACHE[key] = load_encoder(model_name, pretrained, device)
    return _ENCODER_CACHE[key]


@torch.inference_mode()
def embed_pil_images(
    encoder: dict[str, Any],
    images: Sequence[Image.Image],
    batch_size: int = EMBED_BATCH_SIZE,
) -> np.ndarray:
    """Embed PIL images into L2-normalised float32 CLIP features of shape (N, D)."""
    if len(images) == 0:
        return np.empty((0, encoder["embed_dim"]), dtype=np.float32)

    model = encoder["model"]
    preprocess = encoder["preprocess"]
    device = encoder["device"]
    use_half = encoder["use_half"]

    chunks: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        tensor = torch.stack([preprocess(im.convert("RGB")) for im in batch]).to(device)
        if use_half:
            tensor = tensor.half()
        feats = model.encode_image(tensor).float()
        feats = torch.nn.functional.normalize(feats, dim=-1)
        chunks.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)
