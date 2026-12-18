"""Fit the linear probe (logistic regression) on cached CLIP embeddings.

The probe is an L2-regularised binary logistic regression on L2-normalised
frozen CLIP features (REAL=0, FAKE=1). The regularisation strength ``C`` is
chosen on ``splits/val.csv`` only; test/extra-test data are never used here.

Examples (run from the repo root):
    # Full linear probe -> models/clip_linear.joblib
    python clip/fit_linear.py --model ViT-L-14

    # Ablation: 5k training images -> models/clip_linear_n5000.joblib
    python clip/fit_linear.py --max-train-samples 5000 --out models/clip_linear_n5000.joblib

The saved model card is a dict (joblib) with the probe weights, CLIP model
name/tag, chosen C, and the validation sweep. ``clip/predict.py`` loads it.
"""

from __future__ import annotations

import argparse
import inspect
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from clip_utils import (
    DEFAULT_MODELS_DIR,
    REPO_ROOT,
    check_split_alignment,
    load_embeddings,
    model_tag,
    save_json,
    stratified_subsample_indices,
)
from embed import DEFAULT_MODEL_NAME, DEFAULT_PRETRAINED
from knn import sigmoid

DEFAULT_SPLITS_DIR = REPO_ROOT / "splits"


def linear_probs(emb: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    """Return P(FAKE) for L2-normalised embeddings with a linear probe."""
    logits = np.asarray(emb, dtype=np.float32) @ np.asarray(coef, dtype=np.float32) + np.float32(intercept)
    return sigmoid(logits.astype(np.float64))


def classification_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Accuracy (threshold 0.5), ROC-AUC, and average precision (average_precision_score)."""
    labels = np.asarray(labels).astype(int)
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "average_precision": float(average_precision_score(labels, probs)),
    }


def fit_logistic(
    emb: np.ndarray,
    labels: np.ndarray,
    C: float,
    seed: int = 42,
    max_iter: int = 2000,
) -> tuple[np.ndarray, float, int]:
    """Fit L2 logistic regression; return (coef 1D float32, intercept, n_iter)."""
    # scikit-learn 1.10 deprecated ``C`` in favour of ``alpha = 1 / C``; support both.
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        clf = LogisticRegression(alpha=1.0 / C, solver="lbfgs", max_iter=max_iter, random_state=seed)
    else:
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=seed)
    clf.fit(emb, labels)
    return clf.coef_.reshape(-1).astype(np.float32), float(clf.intercept_[0]), int(clf.n_iter_[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit linear probe on cached CLIP embeddings.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="open_clip model name (default: ViT-L-14).")
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--train-name", default="train", help="Cache name for training embeddings.")
    parser.add_argument("--val-name", default="val", help="Cache name for validation embeddings.")
    parser.add_argument("--train-csv", default=str(DEFAULT_SPLITS_DIR / "train.csv"))
    parser.add_argument("--val-csv", default=str(DEFAULT_SPLITS_DIR / "val.csv"))
    parser.add_argument("--out", default=str(DEFAULT_MODELS_DIR / "clip_linear.joblib"))
    parser.add_argument("--metrics-out", default=None, help="Optional JSON path for the sweep + summary.")
    parser.add_argument("--Cs", default="0.01,0.1,1,10", help="Comma-separated C values tuned on val.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Stratified train subset (seed 42).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--skip-align-check", action="store_true", help="Skip cache-vs-split row alignment check.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir)
    tag = model_tag(args.model)

    train_emb, train_rows, _ = load_embeddings(models_dir, tag, args.train_name)
    val_emb, val_rows, _ = load_embeddings(models_dir, tag, args.val_name)
    if not args.skip_align_check:
        check_split_alignment(train_rows, args.train_csv)
        check_split_alignment(val_rows, args.val_csv)

    y_train_all = train_rows["label"].astype(int).to_numpy()
    y_val = val_rows["label"].astype(int).to_numpy()

    keep = stratified_subsample_indices(y_train_all, args.max_train_samples, seed=args.seed)
    x_train = train_emb[keep]
    y_train = y_train_all[keep]
    print(
        f"Linear probe | model={args.model}/{args.pretrained} | train={len(y_train)} (of {len(y_train_all)}) "
        f"| val={len(y_val)} | dim={x_train.shape[1]}"
    )

    cs = [float(c) for c in str(args.Cs).split(",") if c.strip()]
    sweep: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for C in cs:
        t0 = time.perf_counter()
        coef, intercept, n_iter = fit_logistic(x_train, y_train, C=C, seed=args.seed, max_iter=args.max_iter)
        val_probs = linear_probs(val_emb, coef, intercept)
        val_metrics = classification_metrics(y_val, val_probs)
        fit_sec = time.perf_counter() - t0
        record = {
            "C": C,
            "n_iter": n_iter,
            "fit_sec": round(fit_sec, 2),
            "val_accuracy": val_metrics["accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_average_precision": val_metrics["average_precision"],
        }
        sweep.append(record)
        print(
            f"  C={C:<6g} val_acc={record['val_accuracy']:.4f} val_auc={record['val_roc_auc']:.4f} "
            f"val_ap={record['val_average_precision']:.4f} ({fit_sec:.1f}s)"
        )
        # Select by val ROC-AUC (tie-break: val accuracy).
        key = (record["val_roc_auc"], record["val_accuracy"])
        if best is None or key > best["key"]:
            best = {"key": key, "record": record, "coef": coef, "intercept": intercept}

    assert best is not None
    card = {
        "type": "linear",
        "coef": best["coef"],
        "intercept": float(best["intercept"]),
        "feature_norm": "l2",
        "model_name": args.model,
        "pretrained": args.pretrained,
        "model_tag": tag,
        "embed_dim": int(x_train.shape[1]),
        "C": float(best["record"]["C"]),
        "seed": int(args.seed),
        "n_train": int(len(y_train)),
        "n_train_available": int(len(y_train_all)),
        "n_val": int(len(y_val)),
        "trained_on": "splits/train.csv" + (f" (stratified subset of {len(y_train)}, seed {args.seed})" if len(y_train) < len(y_train_all) else ""),
        "threshold": 0.5,
        "val_metrics": {
            "accuracy": best["record"]["val_accuracy"],
            "roc_auc": best["record"]["val_roc_auc"],
            "average_precision": best["record"]["val_average_precision"],
        },
        "sweep": sweep,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(card, out_path)
    print(f"Saved linear probe -> {out_path} (C={card['C']}, val_acc={card['val_metrics']['accuracy']:.4f})")

    if args.metrics_out:
        save_json(args.metrics_out, {"out": str(out_path), "n_train": card["n_train"], "sweep": sweep, "val_metrics": card["val_metrics"], "C": card["C"]})
        print(f"Saved metrics -> {args.metrics_out}")


if __name__ == "__main__":
    main()
