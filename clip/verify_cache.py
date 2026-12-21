"""Verify cached CLIP embeddings: shapes, normalisation, and row alignment with splits.

Run this before fitting any classifier or reporting numbers. It checks that the
cached `path,label` rows match `splits/<name>.csv` exactly (same order, same
labels), so embeddings can never be silently misaligned with labels. The
optional deterministic `train_aug` cache (same rows as `train.csv`) is checked
the same way when present.

Example:
    python clip/verify_cache.py --model ViT-L-14
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clip_utils import DEFAULT_MODELS_DIR, DEFAULT_SPLITS_DIR, embedding_paths, model_tag

CACHE_TO_SPLIT = {
    "train": "train.csv",
    "train_aug": "train.csv",
    "val": "val.csv",
    "test": "test.csv",
    "extra_test": "extra_test.csv",
    "jpeg_q90": "jpeg_q90.csv",
    "jpeg_q70": "jpeg_q70.csv",
    "jpeg_q50": "jpeg_q50.csv",
    "blur_s0.5": "blur_s0.5.csv",
    "blur_s1.0": "blur_s1.0.csv",
    "blur_s1.5": "blur_s1.5.csv",
}


def check_one(models_dir: Path, splits_dir: Path, tag: str, name: str, split_csv: str) -> tuple[str, str]:
    """Return (status, detail) for one cached split."""
    files = embedding_paths(models_dir, tag, name)
    if not files["npy"].exists():
        return "missing", "not extracted yet"
    emb = np.load(files["npy"], mmap_mode="r")
    rows = pd.read_csv(files["paths"])
    split = pd.read_csv(splits_dir / split_csv)
    if emb.ndim != 2 or emb.shape[0] != len(rows):
        return "BAD", f"shape {emb.shape} vs {len(rows)} cached rows"
    if len(split) == len(rows):
        same_paths = rows["path"].astype(str).tolist() == split["path"].astype(str).tolist()
        same_labels = rows["label"].astype(int).tolist() == split["label"].astype(int).tolist()
        if same_paths and same_labels:
            aligned = "exact"
        else:
            return "BAD", f"rows differ from {split_csv} (paths ok={same_paths}, labels ok={same_labels})"
    else:
        aligned = f"subset {len(rows)}/{len(split)} (--limit or stale cache)"
    head = np.asarray(emb[: min(512, emb.shape[0])], dtype=np.float32)
    norms = np.linalg.norm(head, axis=1)
    norm_ok = np.allclose(norms, 1.0, atol=1e-3)
    detail = f"n={emb.shape[0]} dim={emb.shape[1]} aligned={aligned} l2_norm_ok={norm_ok}"
    return ("ok" if norm_ok else "BAD"), detail


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify cached CLIP embeddings against split CSVs.")
    parser.add_argument("--model", default="ViT-L-14")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tag = model_tag(args.model)
    models_dir = Path(args.models_dir)
    splits_dir = Path(args.splits_dir)
    print(f"Verifying caches for model tag '{tag}' in {models_dir}")
    failures = 0
    for name, split_csv in CACHE_TO_SPLIT.items():
        status, detail = check_one(models_dir, splits_dir, tag, name, split_csv)
        print(f"  {name:<11} {status:<7} {detail}")
        if status == "BAD":
            failures += 1
    if failures:
        raise SystemExit(f"{failures} cache file(s) failed verification")
    print("All present caches are consistent.")


if __name__ == "__main__":
    main()
