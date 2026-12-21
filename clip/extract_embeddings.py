"""Extract and cache CLIP embeddings for one split CSV, with shard saving and resume.

Examples (run from the repo root):
    python clip/extract_embeddings.py --name extra_test --csv splits/extra_test.csv
    python clip/extract_embeddings.py --name val        --csv splits/val.csv
    python clip/extract_embeddings.py --name test       --csv splits/test.csv
    python clip/extract_embeddings.py --name train      --csv splits/train.csv
    python clip/extract_embeddings.py --name jpeg_q90   --csv splits/jpeg_q90.csv

    # Extra deterministic blur/JPEG training views for the CLIP probe/kNN
    python clip/extract_embeddings.py --name train_aug --csv splits/train.csv --augment mix

Outputs (model tag defaults to ``vit_l14`` for ViT-L-14):
    models/clip_emb_<tag>_<name>.npy           float32 (N, D), L2-normalised
    models/clip_emb_<tag>_<name>_paths.csv     path,label in the same row order
    models/clip_emb_<tag>_<name>_meta.json     model, dim, counts, throughput

Progress is written every ``--save-every`` batches as ``part_<start_row>.npy``
under ``models/clip_shards/<tag>_<name>/``. If Colab disconnects, re-run the
same command: finished shards are kept and extraction continues from the first
missing row. When all rows are done the shards are merged into the final files.
"""

from __future__ import annotations

import argparse
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from augment import AUGMENT_CHOICES, augment_image
from clip_utils import (
    DEFAULT_MODELS_DIR,
    REPO_ROOT,
    embedding_paths,
    model_tag,
    resolve_data_dir,
    save_json,
    stratified_subsample_indices,
)
from embed import DEFAULT_MODEL_NAME, DEFAULT_PRETRAINED, embed_pil_images, load_encoder

DEFAULT_CSV_DIR = REPO_ROOT / "splits"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract cached CLIP embeddings for one split CSV.")
    parser.add_argument("--name", required=True, help="Short cache name, e.g. train, val, test, extra_test.")
    parser.add_argument("--csv", required=True, help="Split CSV with columns path,label (e.g. splits/train.csv).")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="open_clip model name (default: ViT-L-14).")
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED, help="open_clip pretrained tag (default: openai).")
    parser.add_argument("--data-dir", default=None, help="Override DATA_DIR (images are read from here).")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Where to write cache files.")
    parser.add_argument("--batch-size", type=int, default=256, help="Images per CLIP forward pass.")
    parser.add_argument("--save-every", type=int, default=20, help="Batches per shard flush.")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto).")
    parser.add_argument("--limit", type=int, default=None, help="Stratified subset size for quick benchmarks/prototypes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--augment",
        choices=AUGMENT_CHOICES,
        default="none",
        help="Optional deterministic augmentation before encoding (for probe-training views).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-extract even if a final cache file already exists.")
    parser.add_argument("--keep-shards", action="store_true", help="Do not delete shard files after finalising.")
    return parser.parse_args()


def _list_parts(shards_dir: Path, dim: int | None = None) -> list[tuple[int, Path]]:
    """Return (start_row, path) for existing shard files sorted by start row."""
    if not shards_dir.exists():
        return []
    parts: list[tuple[int, Path]] = []
    for path in shards_dir.glob("part_*.npy"):
        start = int(path.stem.split("_")[-1])
        arr = np.load(path, mmap_mode="r")
        if arr.ndim != 2:
            raise ValueError(f"Corrupt shard (expected 2D array): {path}")
        if dim is not None and arr.shape[1] != dim:
            raise ValueError(f"Shard {path} has dim {arr.shape[1]}, expected {dim}. Delete {shards_dir} and retry.")
        parts.append((start, path))
    return sorted(parts)


def _contiguous_prefix_end(parts: list[tuple[int, Path]]) -> int:
    """Verify shards tile rows [0, done) without gaps/overlap and return done."""
    done = 0
    for start, path in parts:
        length = int(np.load(path, mmap_mode="r").shape[0])
        if start != done:
            raise ValueError(
                f"Non-contiguous shards in {path.parent}: expected start {done}, found {start}. "
                "Delete the shard folder and re-extract."
            )
        done += length
    return done


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = (Path.cwd() / csv_path).resolve() if (Path.cwd() / csv_path).exists() else (REPO_ROOT / csv_path)
    data_dir = resolve_data_dir(args.data_dir)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    tag = model_tag(args.model)
    files = embedding_paths(models_dir, tag, args.name)

    df = pd.read_csv(csv_path)
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Split CSV must have path,label columns: {csv_path}")
    if args.limit is not None and args.limit < len(df):
        keep = stratified_subsample_indices(df["label"].to_numpy(), args.limit, seed=args.seed)
        df = df.iloc[keep].reset_index(drop=True)
    rows = df[["path", "label"]].copy()
    n = len(rows)

    if files["npy"].exists() and not args.overwrite:
        existing = np.load(files["npy"], mmap_mode="r")
        if existing.shape[0] == n:
            print(f"[skip] {files['npy']} already has {n} rows (pass --overwrite to redo).")
            return
        print(f"[warn] {files['npy']} exists with {existing.shape[0]} rows, expected {n}; re-extracting.")

    if args.overwrite:
        for key in ("npy", "paths", "meta"):
            if files[key].exists():
                files[key].unlink()
        if files["shards"].exists():
            shutil.rmtree(files["shards"])

    parts = _list_parts(files["shards"])
    done = _contiguous_prefix_end(parts)
    if done > n:
        raise ValueError(f"Shards cover {done} rows but split has only {n}. Delete {files['shards']} and retry.")

    encoder = load_encoder(args.model, args.pretrained, args.device)
    dim = int(encoder["embed_dim"])
    if parts and np.load(parts[0][1], mmap_mode="r").shape[1] != dim:
        raise ValueError(f"Existing shards have dim != {dim}; delete {files['shards']} and re-extract.")
    print(
        f"Extracting {args.name}: {n} images ({done} already sharded) | model={args.model}/{args.pretrained} "
        f"dim={dim} device={encoder['device']} half={encoder['use_half']} batch={args.batch_size}"
    )

    files["shards"].mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if done < n:
        buf_embeds: list[np.ndarray] = []
        buf_start: int | None = None
        n_batches_done = 0
        pbar = tqdm(total=n - done, desc=f"embed {args.name}", unit="img")
        for start in range(done, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            batch_paths = rows["path"].iloc[start:stop].tolist()
            images: list[Image.Image] = []
            for row_index, rel_path in zip(range(start, stop), batch_paths):
                with Image.open(data_dir / rel_path) as img:
                    pil = img.convert("RGB")
                    if args.augment != "none":
                        pil = augment_image(pil, row_index, kind=args.augment, seed=args.seed)
                    images.append(pil)
            feats = embed_pil_images(encoder, images)
            if buf_start is None:
                buf_start = start
            buf_embeds.append(feats)
            n_batches_done += 1
            pbar.update(len(images))

            is_last = start + args.batch_size >= n
            if n_batches_done % args.save_every == 0 or is_last:
                part_path = files["shards"] / f"part_{buf_start:07d}.npy"
                np.save(part_path, np.concatenate(buf_embeds, axis=0))
                buf_embeds = []
                buf_start = None
        pbar.close()

    elapsed = time.perf_counter() - t0
    processed_now = n - done
    parts = _list_parts(files["shards"], dim=dim)
    final_done = _contiguous_prefix_end(parts)
    if final_done != n:
        raise RuntimeError(f"Shards cover {final_done} rows, expected {n}; re-run the same command to resume.")

    emb = np.concatenate([np.load(path) for _, path in parts], axis=0).astype(np.float32, copy=False)
    if emb.shape != (n, dim):
        raise RuntimeError(f"Final embedding shape {emb.shape} != expected ({n}, {dim})")

    np.save(files["npy"], emb)
    rows.to_csv(files["paths"], index=False)
    meta = {
        "name": args.name,
        "csv": str(csv_path),
        "model_name": args.model,
        "pretrained": args.pretrained,
        "model_tag": tag,
        "embed_dim": dim,
        "n": int(n),
        "feature_norm": "l2",
        "dtype": "float32",
        "limit": args.limit,
        "seed": args.seed,
        "augment": args.augment,
        "batch_size": args.batch_size,
        "preprocess": str(encoder["preprocess"]),
        "elapsed_sec": round(elapsed, 2),
        "processed_this_run": int(processed_now),
        "images_per_sec": round(processed_now / elapsed, 2) if elapsed > 0 else None,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_json(files["meta"], meta)
    if not args.keep_shards:
        shutil.rmtree(files["shards"], ignore_errors=True)

    print(
        f"Saved {files['npy']} shape={emb.shape} | {meta['images_per_sec']} img/s this run "
        f"({elapsed:.1f}s for {processed_now} images)"
    )
    print(f"Paths/labels -> {files['paths']} | meta -> {files['meta']}")


if __name__ == "__main__":
    main()
