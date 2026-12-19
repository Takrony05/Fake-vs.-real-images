"""Step 1 sanity check: extract HOG/LBP/DCT on ~500 training images and print stats.

Usage:
    python handcrafted/prototype.py --n 500
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hc_features import FeatureConfig, dct_features, hog_features, lbp_features, _to_arrays  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="Number of training images (balanced).")
    args = parser.parse_args()

    data_dir = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data"))
    df = pd.read_csv(REPO_ROOT / "splits" / "train.csv")
    sample = df.groupby("label", group_keys=False).sample(n=args.n // 2, random_state=42)

    cfg = FeatureConfig()
    groups: dict[str, list[np.ndarray]] = {"hog": [], "lbp": [], "dct": []}
    t0 = time.perf_counter()
    for rel in sample["path"]:
        with Image.open(data_dir / rel) as img:
            rgb, gray = _to_arrays(img)
        groups["hog"].append(hog_features(gray, cfg))
        groups["lbp"].append(lbp_features(gray, cfg))
        groups["dct"].append(dct_features(rgb, cfg))
    elapsed = time.perf_counter() - t0

    labels = sample["label"].to_numpy()
    print(f"Images: {len(sample)} (REAL={int((labels == 0).sum())}, FAKE={int((labels == 1).sum())})")
    print(f"Extraction time: {elapsed:.2f}s total, {1000 * elapsed / len(sample):.2f} ms/image (1 process)\n")

    total = 0
    for name, feats in groups.items():
        X = np.stack(feats)
        total += X.shape[1]
        real_mean, fake_mean = X[labels == 0].mean(), X[labels == 1].mean()
        print(f"{name.upper():4s} shape={X.shape}  min={X.min():.4f} max={X.max():.4f} "
              f"mean={X.mean():.4f}  NaN={int(np.isnan(X).sum())}  "
              f"mean REAL={real_mean:.4f} FAKE={fake_mean:.4f}")
        print(f"     first image, first 8 values: {np.round(X[0, :8], 4).tolist()}")
    print(f"\nConcatenated feature vector length: {total}")

    lbp = np.stack(groups["lbp"])
    print(f"LBP histogram sums (should be 1.0): min={lbp.sum(1).min():.4f} max={lbp.sum(1).max():.4f}")
    dct = np.stack(groups["dct"])
    print(f"DCT DC term (R channel) mean REAL={dct[labels == 0, 0].mean():.4f} FAKE={dct[labels == 1, 0].mean():.4f}")


if __name__ == "__main__":
    main()
