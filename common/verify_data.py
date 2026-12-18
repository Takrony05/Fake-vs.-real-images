"""Verify on-disk data integrity: split paths, extra_test format/hashes, and distorted MAD."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from evaluate import REPO_ROOT, get_data_dir

CORE_SPLITS = ["train.csv", "val.csv", "test.csv"]
DISTORTED_SPLITS = [
    "jpeg_q90.csv",
    "jpeg_q70.csv",
    "jpeg_q50.csv",
    "blur_s0.5.csv",
    "blur_s1.0.csv",
    "blur_s1.5.csv",
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_splits_exist(data_dir: Path, splits_dir: Path) -> None:
    for name in CORE_SPLITS + ["extra_test.csv"] + DISTORTED_SPLITS:
        df = pd.read_csv(splits_dir / name)
        missing = [p for p in df["path"] if not (data_dir / p).is_file()]
        print(f"[split] {name}: {len(df)} rows, missing={len(missing)}")
        if missing:
            raise FileNotFoundError(f"{name} has missing files, e.g. {missing[:3]}")


def verify_extra_test(data_dir: Path, splits_dir: Path) -> None:
    df = pd.read_csv(splits_dir / "extra_test.csv")
    assert len(df) == 200, f"Expected 200 extra_test rows, got {len(df)}"
    assert df["label"].value_counts().to_dict() == {0: 100, 1: 100}

    extra_hashes: set[str] = set()
    for rel_path in df["path"]:
        p = data_dir / rel_path
        with Image.open(p) as im:
            assert im.size == (32, 32), f"{rel_path} size is {im.size}"
            assert im.mode == "RGB", f"{rel_path} mode is {im.mode}"
        h = file_sha256(p)
        assert h not in extra_hashes, f"Duplicate hash in extra_test: {rel_path}"
        extra_hashes.add(h)

    cifake_hashes: set[str] = set()
    for split_name in CORE_SPLITS:
        sdf = pd.read_csv(splits_dir / split_name)
        for rel_path in sdf["path"]:
            cifake_hashes.add(file_sha256(data_dir / rel_path))

    overlap = extra_hashes & cifake_hashes
    print(
        f"[extra_test] 200 images verified (32x32 RGB, 100/100, unique hashes={len(extra_hashes)}), "
        f"hash overlap with CIFAKE={len(overlap)}"
    )
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping hashes with CIFAKE!"


def verify_distorted_mad(data_dir: Path, splits_dir: Path, sample_n: int = 200) -> None:
    test_df = pd.read_csv(splits_dir / "test.csv").iloc[:sample_n]
    orig_arrays = [
        np.asarray(Image.open(data_dir / p).convert("RGB"), dtype=np.float32)
        for p in test_df["path"]
    ]

    for name in DISTORTED_SPLITS:
        ddf = pd.read_csv(splits_dir / name)
        assert len(ddf) == 20000, f"{name} expected 20000 rows, got {len(ddf)}"
        mads = []
        for orig, d_rel in zip(orig_arrays, ddf["path"].iloc[:sample_n]):
            dist = np.asarray(Image.open(data_dir / d_rel).convert("RGB"), dtype=np.float32)
            mads.append(float(np.mean(np.abs(orig - dist))))
        print(f"[distorted] {name}: 20000 rows, sample MAD={np.mean(mads):.3f}")


def main() -> None:
    data_dir = get_data_dir(None)
    splits_dir = REPO_ROOT / "splits"
    verify_splits_exist(data_dir, splits_dir)
    verify_extra_test(data_dir, splits_dir)
    verify_distorted_mad(data_dir, splits_dir)
    print("All on-disk data checks PASSED.")


if __name__ == "__main__":
    main()
