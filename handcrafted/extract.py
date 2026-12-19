"""Step 2: extract and cache handcrafted features for the train/val splits.

For each split this writes, under models/:
    handcrafted_features_<split>_hog8_lbp_dct.npy   main features (N, 526)
    handcrafted_features_<split>_hog4.npy           HOG with 4x4 cells (N, 1764), for the parameter study
    handcrafted_labels_<split>.npy                  labels (N,), 0 = REAL, 1 = FAKE
    handcrafted_features_meta.json                  shapes, timings and feature settings

Rows follow the order of splits/<split>.csv. Test sets are never extracted here:
they are only seen through predict.py and common/evaluate.py.

Usage:
    python handcrafted/extract.py                      # train + val, all CPU cores
    python handcrafted/extract.py --max-samples 5000   # quick prototype
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hc_features import FeatureConfig, extract_from_paths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

# Feature blocks cached to disk. The parameter study combines column slices of these.
BLOCKS: dict[str, FeatureConfig] = {
    "hog8_lbp_dct": FeatureConfig(),
    "hog4": FeatureConfig(hog_cell=4, use_lbp=False, use_dct=False),
}
ALLOWED_SPLITS = ("train", "val")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=list(ALLOWED_SPLITS), choices=ALLOWED_SPLITS)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--max-samples", type=int, default=None, help="Stratified subset per split (seed 42).")
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", str(REPO_ROOT / "data")))
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow a --max-samples run to replace an existing full-size cache.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = MODELS_DIR / "handcrafted_features_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.max_samples and not args.overwrite:
        full = [s for s in args.splits if meta.get(s, {}).get("subset") is None and s in meta]
        if full:
            sys.exit(f"A full-size cache exists for {full}; a --max-samples run would replace it. "
                     "Add --overwrite if that is intended.")
    meta["blocks"] = {name: cfg.to_dict() for name, cfg in BLOCKS.items()}

    for split in args.splits:
        df = pd.read_csv(REPO_ROOT / "splits" / f"{split}.csv")
        if args.max_samples and args.max_samples < len(df):
            frac = args.max_samples / len(df)
            df = df.groupby("label", group_keys=False).sample(frac=frac, random_state=42)
        paths = [data_dir / p for p in df["path"]]
        labels = df["label"].astype(np.int8).to_numpy()
        np.save(MODELS_DIR / f"handcrafted_labels_{split}.npy", labels)

        split_meta: dict = {"n": len(df), "n_real": int((labels == 0).sum()), "n_fake": int((labels == 1).sum()),
                            "subset": args.max_samples, "workers": args.workers}
        for name, cfg in BLOCKS.items():
            t0 = time.perf_counter()
            X = extract_from_paths(paths, cfg, workers=args.workers, desc=f"{split}/{name}")
            elapsed = time.perf_counter() - t0
            out = MODELS_DIR / f"handcrafted_features_{split}_{name}.npy"
            np.save(out, X)
            assert np.isfinite(X).all(), f"non-finite values in {out}"
            split_meta[name] = {"shape": list(X.shape), "seconds": round(elapsed, 2),
                                "ms_per_image_wall": round(1000 * elapsed / len(df), 3)}
            print(f"{split}/{name}: {X.shape} in {elapsed:.1f}s -> {out.relative_to(REPO_ROOT)}")
        meta[split] = split_meta
        meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Saved metadata -> {meta_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
