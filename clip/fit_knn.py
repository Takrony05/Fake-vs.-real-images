"""Build and save the kNN classifier model card from cached training embeddings.

``score_rule="bank_topk"`` compares the mean of the top-``k`` cosine
similarities to the REAL training bank with the mean of the top-``k``
similarities to the FAKE training bank (``k=1`` is Ojha et al.'s rule; for
``k>1`` this smooths the nearest-bank rule over several neighbours). The
optional feed-forward ``feature_transform`` (e.g. ``l2_whiten``) is fitted on
the clean training split and stored in the card so inference applies the same
transform. ``score_rule="vote"`` is the earlier majority-vote ablation.

Examples (run from the repo root):
    python clip/fit_knn.py --model ViT-B-32 --augment-name train_aug \\
        --feature-transform l2_whiten --whiten-eps 0.0003 \\
        --k 13 --score-rule bank_topk

    python clip/fit_knn.py --model ViT-L-14 --k 1 --out models/clip_knn_k1.joblib

The training bank is every row of the cached training split (or a stratified
subset with ``--max-train-samples``, seed 42), optionally plus a row-aligned
augmented cache (``--augment-name``).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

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
from feature_transform import DEFAULT_WHITEN_EPS, FEATURE_TRANSFORMS, fit_feature_transform
from fit_linear import classification_metrics
from knn import fit_knn, predict_proba

DEFAULT_SPLITS_DIR = REPO_ROOT / "splits"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build kNN classifier card from cached CLIP embeddings.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="open_clip model name.")
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--train-name", default="train")
    parser.add_argument("--val-name", default="val")
    parser.add_argument("--train-csv", default=str(DEFAULT_SPLITS_DIR / "train.csv"))
    parser.add_argument("--val-csv", default=str(DEFAULT_SPLITS_DIR / "val.csv"))
    parser.add_argument("--out", default=str(DEFAULT_MODELS_DIR / "clip_knn.joblib"))
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--k", type=int, default=1, help="1 = paper's nearest-bank rule; >1 depends on --score-rule.")
    parser.add_argument(
        "--score-rule",
        choices=["vote", "bank_topk"],
        default=None,
        help="k>1 rule: overall majority vote (old default) or mean top-k similarity per class bank.",
    )
    parser.add_argument("--tau", type=float, default=20.0, help="Sigmoid temperature for bank scores (cosmetic).")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Stratified train subset (seed 42).")
    parser.add_argument("--augment-name", default=None, help="Optional augmented cache (e.g. train_aug) added to the bank.")
    parser.add_argument("--feature-transform", choices=FEATURE_TRANSFORMS, default="l2")
    parser.add_argument("--whiten-eps", type=float, default=DEFAULT_WHITEN_EPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compress", type=int, default=3, help="joblib compression level for the saved bank.")
    parser.add_argument("--skip-align-check", action="store_true")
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

    x_train = x_train_clean
    y_train = y_train_clean
    n_aug = 0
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
        x_train = np.concatenate([x_train_clean, aug_emb[keep]], axis=0)
        y_train = np.concatenate([y_train_clean, y_aug], axis=0)
        n_aug = int(len(y_aug))

    ft = fit_feature_transform(x_train_clean, args.feature_transform, args.whiten_eps)

    t0 = time.perf_counter()
    model = fit_knn(
        x_train,
        y_train,
        k=args.k,
        tau=args.tau,
        feature_transform=ft,
        score_rule=args.score_rule,
    )
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_probs = predict_proba(model, val_emb)
    score_sec = time.perf_counter() - t1
    val_metrics = classification_metrics(y_val, val_probs)

    model.update(
        {
            "model_name": args.model,
            "pretrained": args.pretrained,
            "model_tag": tag,
            "seed": int(args.seed),
            "n_train": int(len(y_train)),
            "n_train_clean": int(len(y_train_clean)),
            "n_train_augmented": n_aug,
            "n_train_available": int(len(y_train_all)),
            "augment_name": args.augment_name,
            "trained_on": "splits/train.csv"
            + (f" + augmented cache '{args.augment_name}'" if n_aug else "")
            + (f" (stratified subset of {len(keep)}, seed {args.seed})" if len(keep) < len(y_train_all) else "")
            + f"; feature_transform={args.feature_transform}",
            "threshold": 0.5,
            "val_metrics": val_metrics,
            "scoring_sec_on_val": round(score_sec, 2),
            "val_score_ms_per_image": round(1000.0 * score_sec / max(len(y_val), 1), 4),
        }
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path, compress=args.compress)
    print(
        f"Saved kNN model (k={model['k']}, rule={model.get('score_rule')}, bank={model['n_train']}, dim={model['embed_dim']}) -> {out_path} "
        f"[{out_path.stat().st_size / 1e6:.1f} MB]"
    )
    print(
        f"Val: acc={val_metrics['accuracy']:.4f} auc={val_metrics['roc_auc']:.4f} "
        f"ap={val_metrics['average_precision']:.4f} | bank scoring {model['val_score_ms_per_image']:.3f} ms/image"
    )
    if args.metrics_out:
        save_json(
            args.metrics_out,
            {
                "out": str(out_path),
                "k": model["k"],
                "score_rule": model.get("score_rule"),
                "tau": model["tau"],
                "n_train": model["n_train"],
                "val_metrics": val_metrics,
                "scoring_sec_on_val": model["scoring_sec_on_val"],
            },
        )
        print(f"Saved metrics -> {args.metrics_out}")


if __name__ == "__main__":
    main()
