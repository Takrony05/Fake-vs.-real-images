"""Fit the linear probe (logistic regression) on cached CLIP embeddings.

The probe is an L2-regularised binary logistic regression on frozen CLIP
features (REAL=0, FAKE=1). An optional train-fitted feature transform
(``--feature-transform l2_whiten`` etc.) is stored in the saved card, and an
optional row-aligned augmented cache (``--augment-name train_aug``, blur/JPEG
views from ``extract_embeddings.py --augment mix``) can be added to the probe
training set with a tunable sample weight (``--aug-weight``). Regularisation
``C`` is chosen on ``splits/val.csv`` only; test/extra-test data are never
used here.

Examples (run from the repo root):
    # Final probe -> models/clip_linear.joblib
    python clip/fit_linear.py --model ViT-L-14

    # Augmented + whitened probe (the configuration used in the report)
    python clip/fit_linear.py --model ViT-B-32 --augment-name train_aug \\
        --aug-weight 0.25 --feature-transform l2_whiten --whiten-eps 0.001

    # Ablation: 5k training images -> models/clip_linear_n5000.joblib
    python clip/fit_linear.py --max-train-samples 5000 --out models/clip_linear_n5000.joblib

The saved model card is a dict (joblib) with the probe weights, CLIP model
name/tag, chosen C, the feature transform, and the validation sweep.
``clip/predict.py`` loads it.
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
from feature_transform import (
    DEFAULT_WHITEN_EPS,
    FEATURE_TRANSFORMS,
    apply_feature_transform,
    fit_feature_transform,
)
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
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    """Fit L2 logistic regression; return (coef 1D float32, intercept, n_iter)."""
    # scikit-learn 1.10 deprecated ``C`` in favour of ``alpha = 1 / C``; support both.
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        clf = LogisticRegression(alpha=1.0 / C, solver="lbfgs", max_iter=max_iter, random_state=seed)
    else:
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=seed)
    clf.fit(emb, labels, sample_weight=sample_weight)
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
    parser.add_argument("--Cs", default="0.01,0.1,1,10,100", help="Comma-separated C values tuned on val.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Stratified train subset (seed 42).")
    parser.add_argument("--augment-name", default=None, help="Optional augmented cache (e.g. train_aug) added to the probe training set.")
    parser.add_argument("--aug-weight", type=float, default=1.0, help="Sample weight for augmented rows relative to clean rows (default 1.0).")
    parser.add_argument("--feature-transform", choices=FEATURE_TRANSFORMS, default="l2")
    parser.add_argument("--whiten-eps", type=float, default=DEFAULT_WHITEN_EPS)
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
    x_train_clean = train_emb[keep]
    y_train_clean = y_train_all[keep]
    x_train_raw = x_train_clean
    y_train = y_train_clean
    n_aug = 0
    weight: np.ndarray | None = None
    if args.augment_name:
        aug_emb, aug_rows, _ = load_embeddings(models_dir, tag, args.augment_name)
        if not args.skip_align_check:
            check_split_alignment(aug_rows, args.train_csv)
        if len(aug_rows) != len(train_rows):
            raise ValueError(
                f"Augmented cache '{args.augment_name}' has {len(aug_rows)} rows but train cache has {len(train_rows)}; "
                "rebuild the augmented cache for the full split row-for-row."
            )
        y_aug = aug_rows["label"].astype(int).to_numpy()[keep]
        x_train_raw = np.concatenate([x_train_clean, aug_emb[keep]], axis=0)
        y_train = np.concatenate([y_train_clean, y_aug], axis=0)
        n_aug = int(len(y_aug))
        if float(args.aug_weight) != 1.0:
            weight = np.concatenate([np.ones(len(y_train_clean), dtype=np.float32), np.full(n_aug, float(args.aug_weight), dtype=np.float32)])

    ft = fit_feature_transform(x_train_clean, args.feature_transform, args.whiten_eps)
    x_train = apply_feature_transform({"feature_transform": ft}, x_train_raw)
    val_emb_t = apply_feature_transform({"feature_transform": ft}, val_emb)
    print(
        f"Linear probe | model={args.model}/{args.pretrained} | train={len(y_train)} (of {len(y_train_all)} clean"
        + (f" + {n_aug} augmented (weight {args.aug_weight:g})" if n_aug else "")
        + f") | val={len(y_val)} | dim={x_train.shape[1]} | transform={args.feature_transform}"
    )

    cs = [float(c) for c in str(args.Cs).split(",") if c.strip()]
    sweep: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for C in cs:
        t0 = time.perf_counter()
        coef, intercept, n_iter = fit_logistic(
            x_train, y_train, C=C, seed=args.seed, max_iter=args.max_iter, sample_weight=weight
        )
        val_probs = linear_probs(val_emb_t, coef, intercept)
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
        "feature_transform": ft,
        "model_name": args.model,
        "pretrained": args.pretrained,
        "model_tag": tag,
        "embed_dim": int(x_train.shape[1]),
        "C": float(best["record"]["C"]),
        "seed": int(args.seed),
        "n_train": int(len(y_train)),
        "n_train_clean": int(len(y_train_clean)),
        "n_train_augmented": n_aug,
        "augment_name": args.augment_name,
        "aug_weight": float(args.aug_weight),
        "n_train_available": int(len(y_train_all)),
        "n_val": int(len(y_val)),
        "trained_on": "splits/train.csv"
        + (f" + augmented cache '{args.augment_name}'" if n_aug else "")
        + (f" (stratified subset of {len(keep)}, seed {args.seed})" if len(keep) < len(y_train_all) else "")
        + f"; feature_transform={args.feature_transform}",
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
