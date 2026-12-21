"""k-nearest-neighbour classifiers over frozen CLIP embeddings (Ojha et al.).

All distances are cosine similarities (= dot products of L2-normalised
transformed features; an optional train-fitted feature transform stored in the
model card is applied first).

* ``bank_topk`` (``k == 1`` is the paper's rule):
  compare the top-``k`` REAL training similarities with the top-``k`` FAKE
  training similarities, averaged within each class bank. The query is FAKE
  iff ``mean_topk(sim_fake) > mean_topk(sim_real)``; the returned probability
  is ``sigmoid(tau * (mean_topk(sim_fake) - mean_topk(sim_real)))`` so ``tau``
  only controls confidence and does not change accuracy or ROC-AUC. For k=1
  this is exactly "closest fake closer than closest real".
* ``vote`` (earlier k>1 ablation): majority vote among the ``k`` nearest
  training images overall; probability = fraction of those neighbours that are
  FAKE. Odd ``k`` avoids ties at the 0.5 threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from feature_transform import apply_feature_transform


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
    feature_transform: dict[str, Any] | None = None,
    score_rule: str | None = None,
) -> dict:
    """Build a kNN model dict from raw embeddings and optional feature transform.

    ``score_rule``:
      * ``nearest_bank`` / ``bank_topk`` - compare the mean similarity of the
        top-``k`` real training images with the top-``k`` fake training images
        (k=1 is Ojha et al.'s closest-real vs. closest-fake rule).
      * ``vote`` - majority label among the k nearest training images overall.
    """
    ft = feature_transform if feature_transform is not None else {"type": "l2"}
    bank = apply_feature_transform({"feature_transform": ft}, np.asarray(train_emb, dtype=np.float32))
    labels = np.asarray(train_labels, dtype=np.int8).reshape(-1)
    if bank.shape[0] != labels.shape[0]:
        raise ValueError(f"embeddings ({bank.shape[0]}) and labels ({labels.shape[0]}) length mismatch")
    if bank.shape[0] == 0:
        raise ValueError("empty training bank")
    if int(k) < 1:
        raise ValueError("k must be >= 1")
    if score_rule is None:
        score_rule = "bank_topk" if int(k) == 1 else "vote"
    if score_rule not in {"bank_topk", "nearest_bank", "vote"}:
        raise ValueError(f"Unknown kNN score_rule {score_rule!r}")
    if int(k) == 1:
        score_rule = "bank_topk"

    model = {
        "type": "knn",
        "k": int(k),
        "tau": float(tau),
        "chunk_size": int(chunk_size),
        "score_rule": score_rule,
        "feature_norm": "l2",
        "feature_transform": ft,
        "n_train": int(bank.shape[0]),
        "embed_dim": int(bank.shape[1]),
    }
    if score_rule in {"bank_topk", "nearest_bank"}:
        real_bank = bank[labels == 0]
        fake_bank = bank[labels == 1]
        if real_bank.shape[0] == 0 or fake_bank.shape[0] == 0:
            raise ValueError("bank_topk kNN needs at least one REAL and one FAKE training embedding")
        if int(k) > min(real_bank.shape[0], fake_bank.shape[0]):
            raise ValueError(f"k={k} exceeds a class bank size")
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
    queries = apply_feature_transform(knn_model, query_emb)
    n = queries.shape[0]
    probs = np.empty(n, dtype=np.float64)
    if n == 0:
        return probs

    rule = str(knn_model.get("score_rule", "bank_topk" if k == 1 else "vote"))
    if k == 1 or rule in {"bank_topk", "nearest_bank"}:
        real_bank = np.asarray(knn_model["real_bank"], dtype=np.float32)
        fake_bank = np.asarray(knn_model["fake_bank"], dtype=np.float32)
        kk = min(k, real_bank.shape[0], fake_bank.shape[0])
        chunk_size = min(chunk_size, 512)
        for start in range(0, n, chunk_size):
            q = queries[start : start + chunk_size]
            sims_real = q @ real_bank.T
            sim_real = sims_real.max(axis=1) if kk == 1 else np.partition(
                sims_real, sims_real.shape[1] - kk, axis=1
            )[:, -kk:].mean(axis=1)
            sims_fake = q @ fake_bank.T
            sim_fake = sims_fake.max(axis=1) if kk == 1 else np.partition(
                sims_fake, sims_fake.shape[1] - kk, axis=1
            )[:, -kk:].mean(axis=1)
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
