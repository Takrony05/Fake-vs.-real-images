"""Build and save the kNN classifier model card from cached training embeddings.

``k=1`` is Ojha et al.'s rule (closest real vs. closest fake bank, smooth
sigmoid score with ``tau=20``); see ``clip/knn.py``. For ``k>1`` the card uses
majority voting among the k nearest training images (vote fraction).

Examples (run from the repo root):
    python clip/fit_knn.py --model ViT-L-14                    # -> models/clip_knn.joblib (k=1)
    python clip/fit_knn.py --k 5 --out models/clip_knn_k5.joblib
    python clip/fit_knn.py --max-train-samples 5000 --out /tmp/knn_sub.joblib

The training bank is every row of the cached training split (or a stratified
subset with ``--max-train-samples``, seed 42). Nothing is tuned here.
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
    parser.add_argument("--k", type=int, default=1, help="1 = paper's nearest-bank rule; >1 = majority vote.")
    parser.add_argument("--tau", type=float, default=20.0, help="Sigmoid temperature for k=1 scores (cosmetic).")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Stratified train subset (seed 42).")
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

    t0 = time.perf_counter()
    model = fit_knn(train_emb[keep], y_train_all[keep], k=args.k, tau=args.tau)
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
            "n_train": int(len(keep)),
            "n_train_available": int(len(y_train_all)),
            "trained_on": "splits/train.csv"
            + (f" (stratified subset of {len(keep)}, seed {args.seed})" if len(keep) < len(y_train_all) else ""),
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
        f"Saved kNN model (k={model['k']}, bank={len(keep)}, dim={model['embed_dim']}) -> {out_path} "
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
                "tau": model["tau"],
                "n_train": model["n_train"],
                "val_metrics": val_metrics,
                "scoring_sec_on_val": model["scoring_sec_on_val"],
            },
        )
        print(f"Saved metrics -> {args.metrics_out}")


if __name__ == "__main__":
    main()
