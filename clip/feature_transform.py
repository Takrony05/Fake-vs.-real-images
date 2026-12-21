"""Optional train-fitted feature transforms stored inside Person 4's model cards.

All cached CLIP embeddings are already L2-normalised 512-d vectors. A model
card may optionally ask for a stronger transform fitted on the training
embeddings only:

* ``l2``          - identity on L2-normalised features (default; old cards).
* ``l2_center``   - subtract train mean, re-normalise.
* ``l2_zscore``   - per-dimension standardisation, re-normalise.
* ``l2_whiten``   - train-covariance whitening with shrinkage ``eps``, re-normalise.

Because the transform is saved inside the joblib model card, ``predict.py``
applies the same transform at inference time and the cached test/extra splits
never influence it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_TRANSFORMS = ("l2", "l2_center", "l2_zscore", "l2_whiten")
DEFAULT_WHITEN_EPS = 1e-3


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalise rows of ``x`` (float32)."""
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(np.float32, copy=False)


def fit_feature_transform(
    train_emb: np.ndarray,
    kind: str = "l2",
    whiten_eps: float = DEFAULT_WHITEN_EPS,
) -> dict[str, Any]:
    """Fit a feature transform on training embeddings only; return a JSON/joblib-safe dict."""
    if kind not in FEATURE_TRANSFORMS:
        raise ValueError(f"Unknown feature transform {kind!r}; expected one of {FEATURE_TRANSFORMS}")
    x = np.asarray(train_emb, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"train_emb must be 2D, got shape {x.shape}")
    if kind == "l2":
        return {"type": "l2"}

    mean = x.mean(axis=0, keepdims=True).astype(np.float32)
    if kind == "l2_center":
        return {"type": "l2_center", "mean": mean.reshape(-1).astype(np.float32)}
    if kind == "l2_zscore":
        std = np.maximum(x.std(axis=0, keepdims=True).astype(np.float32), 1e-6)
        return {
            "type": "l2_zscore",
            "mean": mean.reshape(-1).astype(np.float32),
            "std": std.reshape(-1).astype(np.float32),
        }

    # Full-rank covariance whitening with shrinkage eps (512x512 on ViT-B-32).
    xc = x - mean
    cov = (xc.T @ xc) / np.float32(xc.shape[0])
    evals, evecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    scale = 1.0 / np.sqrt(evals + float(whiten_eps))
    matrix = (evecs * scale[None, :]).astype(np.float32)
    return {
        "type": "l2_whiten",
        "mean": mean.reshape(-1).astype(np.float32),
        "matrix": matrix,
        "eps": float(whiten_eps),
    }


def apply_feature_transform(card: dict[str, Any], emb: np.ndarray) -> np.ndarray:
    """Apply the feature transform stored in a model card (or raw transform dict)."""
    x = np.asarray(emb, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    ft = card.get("feature_transform")
    if not isinstance(ft, dict):
        # Backward compatibility: older cards only say feature_norm = l2.
        ft = {"type": "l2"}
    kind = str(ft.get("type", "l2"))
    if kind in ("l2", "none"):
        return l2_normalize_rows(x)
    if kind == "l2_center":
        return l2_normalize_rows(x - np.asarray(ft["mean"], dtype=np.float32))
    if kind == "l2_zscore":
        mean = np.asarray(ft["mean"], dtype=np.float32)
        std = np.asarray(ft["std"], dtype=np.float32)
        return l2_normalize_rows((x - mean) / np.maximum(std, 1e-6))
    if kind == "l2_whiten":
        mean = np.asarray(ft["mean"], dtype=np.float32)
        matrix = np.asarray(ft["matrix"], dtype=np.float32)
        return l2_normalize_rows((x - mean) @ matrix)
    raise ValueError(f"Unsupported feature transform type in model card: {kind!r}")
