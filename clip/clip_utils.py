"""Small shared helpers for Person 4's CLIP feature pipeline (no torch dependency)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_SPLITS_DIR = REPO_ROOT / "splits"

_MODEL_TAGS = {
    "ViT-L-14": "vit_l14",
    "ViT-B-32": "vit_b32",
    "ViT-B-16": "vit_b16",
    "ViT-L-14-336": "vit_l14_336",
}


def model_tag(model_name: str) -> str:
    """Return a filesystem-friendly tag for an open_clip model name (e.g. 'ViT-L-14' -> 'vit_l14')."""
    if model_name in _MODEL_TAGS:
        return _MODEL_TAGS[model_name]
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve DATA_DIR from argument, environment variable, or the repo default (`repo/data`)."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return DEFAULT_DATA_DIR


def stratified_subsample_indices(labels: np.ndarray | pd.Series, max_samples: int | None, seed: int = 42) -> np.ndarray:
    """Return sorted indices of a class-balanced random subset of size <= max_samples (seed 42)."""
    labels_arr = np.asarray(labels).astype(int).reshape(-1)
    if max_samples is None or max_samples >= labels_arr.size:
        return np.arange(labels_arr.size)
    if max_samples < 2:
        raise ValueError("max_samples must be at least 2 to keep both classes")

    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for cls in np.unique(labels_arr):
        cls_idx = np.flatnonzero(labels_arr == cls)
        n_cls = int(round(max_samples * cls_idx.size / labels_arr.size))
        n_cls = max(1, min(cls_idx.size, n_cls))
        chosen.append(rng.choice(cls_idx, size=n_cls, replace=False))
    return np.sort(np.concatenate(chosen))


def embedding_paths(models_dir: str | Path, tag: str, name: str) -> dict[str, Path]:
    """Return the cache file paths for one (model tag, split name) pair."""
    models_dir = Path(models_dir)
    stem = f"clip_emb_{tag}_{name}"
    return {
        "npy": models_dir / f"{stem}.npy",
        "paths": models_dir / f"{stem}_paths.csv",
        "meta": models_dir / f"{stem}_meta.json",
        "shards": models_dir / "clip_shards" / f"{tag}_{name}",
    }


def load_embeddings(models_dir: str | Path, tag: str, name: str) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Load cached embeddings, their (path, label) table, and metadata."""
    files = embedding_paths(models_dir, tag, name)
    if not files["npy"].exists() or not files["paths"].exists():
        raise FileNotFoundError(
            f"Cached embeddings not found: {files['npy']}. "
            "Run clip/extract_embeddings.py for this split first."
        )
    emb = np.load(files["npy"])
    paths_df = pd.read_csv(files["paths"])
    meta: dict[str, Any] = {}
    if files["meta"].exists():
        with open(files["meta"], encoding="utf-8") as f:
            meta = json.load(f)
    if emb.ndim != 2 or emb.shape[0] != len(paths_df):
        raise ValueError(
            f"Embedding/row mismatch for {files['npy']}: shape {emb.shape} vs {len(paths_df)} rows"
        )
    return emb, paths_df, meta


def check_split_alignment(paths_df: pd.DataFrame, split_csv: str | Path) -> pd.DataFrame:
    """Check cached rows equal the split CSV (same paths, same order, same labels); return the split table."""
    split = pd.read_csv(split_csv)
    same_paths = paths_df["path"].astype(str).tolist() == split["path"].astype(str).tolist()
    same_labels = paths_df["label"].astype(int).tolist() == split["label"].astype(int).tolist()
    if not (same_paths and same_labels):
        raise ValueError(
            f"Cached rows do not match {split_csv} (paths ok={same_paths}, labels ok={same_labels}). "
            "Re-extract the split without --limit, or delete the stale cache files."
        )
    return split


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with UTF-8 encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
