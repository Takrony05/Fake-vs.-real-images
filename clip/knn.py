"""k-nearest-neighbour classifier over L2-normalised CLIP embeddings (Ojha et al.).

Two rules, both on cosine similarity (= dot product of L2-normalised vectors):

* ``k == 1`` (the paper's rule, used for the headline ``clip_knn`` method):
  compare the closest REAL training image with the closest FAKE training image.
  The query is FAKE iff its closest fake is closer than its closest real
  (``max(sim_fake) > max(sim_real)``, which is also the class of the single
  nearest neighbour overall). The returned probability is
  ``sigmoid(tau * (max_sim_fake - max_sim_real))``, so ``tau`` only controls
  confidence and does not change accuracy or ROC-AUC.
* ``k > 1`` (ablation): majority vote among the ``k`` nearest training images
  overall; the returned probability is the fraction of those neighbours that
  are FAKE. Odd ``k`` avoids ties at the 0.5 threshold.
"""

from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalise rows of ``x`` (float32)."""
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid returning float64."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_knn(
    train_emb: np.ndarray,
    train_labels: np.ndarray,
    k: int = 1,
    tau: float = 20.0,
    chunk_size: int = 1024,
) -> dict:
    """Build a kNN model dict from training embeddings (L2-normalised here)."""
    bank = l2_normalize(train_emb)
    labels = np.asarray(train_labels, dtype=np.int8).reshape(-1)
    if bank.shape[0] != labels.shape[0]:
        raise ValueError(f"embeddings ({bank.shape[0]}) and labels ({labels.shape[0]}) length mismatch")
    if bank.shape[0] == 0:
        raise ValueError("empty training bank")
    if int(k) < 1:
        raise ValueError("k must be >= 1")

    model = {
        "type": "knn",
        "k": int(k),
        "tau": float(tau),
        "chunk_size": int(chunk_size),
        "feature_norm": "l2",
        "n_train": int(bank.shape[0]),
        "embed_dim": int(bank.shape[1]),
    }
    if int(k) == 1:
        real_bank = bank[labels == 0]
        fake_bank = bank[labels == 1]
        if real_bank.shape[0] == 0 or fake_bank.shape[0] == 0:
            raise ValueError("k=1 kNN needs at least one REAL and one FAKE training embedding")
        # Stored as separate class banks so prediction does not copy them on every call.
        model["real_bank"] = real_bank
        model["fake_bank"] = fake_bank
    else:
        model["bank"] = bank
        model["labels"] = labels
    return model


def predict_proba(knn_model: dict, query_emb: np.ndarray) -> np.ndarray:
    """Return P(FAKE) in [0, 1] for L2-normalised query embeddings, shape (N,)."""
    if knn_model.get("type") != "knn":
        raise ValueError("expected a kNN model dict from fit_knn")
    k = int(knn_model["k"])
    tau = float(knn_model.get("tau", 20.0))
    chunk_size = int(knn_model.get("chunk_size", 1024))
    queries = l2_normalize(query_emb)
    n = queries.shape[0]
    probs = np.empty(n, dtype=np.float64)
    if n == 0:
        return probs

    if k == 1:
        real_bank = np.asarray(knn_model["real_bank"], dtype=np.float32)
        fake_bank = np.asarray(knn_model["fake_bank"], dtype=np.float32)
        for start in range(0, n, chunk_size):
            q = queries[start : start + chunk_size]
            sim_real = (q @ real_bank.T).max(axis=1)
            sim_fake = (q @ fake_bank.T).max(axis=1)
            probs[start : start + chunk_size] = sigmoid(tau * (sim_fake - sim_real))
    else:
        bank = np.asarray(knn_model["bank"], dtype=np.float32)
        labels = np.asarray(knn_model["labels"])
        kk = min(k, bank.shape[0])
        for start in range(0, n, chunk_size):
            q = queries[start : start + chunk_size]
            sims = q @ bank.T
            top_idx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
            probs[start : start + chunk_size] = labels[top_idx].astype(np.float64).mean(axis=1)
    return probs
