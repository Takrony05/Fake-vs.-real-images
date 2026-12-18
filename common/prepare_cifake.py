"""Download (if needed), verify CIFAKE structure, and generate stratified CSV splits."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from evaluate import REPO_ROOT, get_data_dir

DATASET_SLUG = "birdy654/cifake-real-and-ai-generated-synthetic-images"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_split_roots(cifake_dir: Path) -> tuple[Path, Path]:
    """Locate train/ and test/ directories inside cifake_dir."""
    if (cifake_dir / "train").is_dir() and (cifake_dir / "test").is_dir():
        return cifake_dir / "train", cifake_dir / "test"
    for sub in cifake_dir.iterdir():
        if sub.is_dir() and (sub / "train").is_dir() and (sub / "test").is_dir():
            return sub / "train", sub / "test"
    raise FileNotFoundError(
        f"Could not find 'train/' and 'test/' folders under {cifake_dir}. "
        "Expected train/REAL, train/FAKE, test/REAL, test/FAKE."
    )


def collect_labeled_paths(split_dir: Path, data_dir: Path) -> pd.DataFrame:
    """Collect relative paths and integer labels (0=REAL, 1=FAKE) from a split dir."""
    rows: list[dict[str, object]] = []
    for class_name, label in [("REAL", 0), ("FAKE", 1)]:
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory not found: {class_dir}")
        files = sorted(
            p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
        )
        for file_path in files:
            rel_path = file_path.relative_to(data_dir).as_posix()
            rows.append({"path": rel_path, "label": label})
    return pd.DataFrame(rows)


def download_cifake(cifake_dir: Path) -> None:
    """Download CIFAKE via kagglehub into cifake_dir."""
    import kagglehub

    downloaded_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    cifake_dir.mkdir(parents=True, exist_ok=True)
    for item in downloaded_path.iterdir():
        target = cifake_dir / item.name
        if target.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def create_splits(
    data_dir: Path,
    splits_dir: Path,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> None:
    """Verify CIFAKE folder structure and write train.csv, val.csv, test.csv."""
    cifake_dir = data_dir / "cifake"
    train_root, test_root = find_split_roots(cifake_dir)

    full_train_df = collect_labeled_paths(train_root, data_dir)
    test_df = collect_labeled_paths(test_root, data_dir)

    train_df, val_df = train_test_split(
        full_train_df,
        test_size=val_fraction,
        random_state=seed,
        stratify=full_train_df["label"],
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.sort_values("path").to_csv(splits_dir / "train.csv", index=False)
    val_df.sort_values("path").to_csv(splits_dir / "val.csv", index=False)
    test_df.sort_values("path").to_csv(splits_dir / "test.csv", index=False)

    print(f"CIFAKE train root: {train_root}")
    print(f"CIFAKE test root:  {test_root}")
    print(
        f"Saved splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )
    print("Label counts (0=REAL, 1=FAKE):")
    print("  train:", train_df["label"].value_counts().to_dict())
    print("  val:  ", val_df["label"].value_counts().to_dict())
    print("  test: ", test_df["label"].value_counts().to_dict())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/verify CIFAKE and build splits.")
    parser.add_argument("--data-dir", default=None, help="Override DATA_DIR.")
    parser.add_argument("--splits-dir", default=str(REPO_ROOT / "splits"), help="Output splits directory.")
    parser.add_argument("--skip-download", action="store_true", help="Only verify existing data/cifake and build splits.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = get_data_dir(args.data_dir)
    cifake_dir = data_dir / "cifake"

    if not args.skip_download and not cifake_dir.exists():
        print(f"Downloading {DATASET_SLUG} into {cifake_dir}...")
        download_cifake(cifake_dir)

    create_splits(data_dir=data_dir, splits_dir=Path(args.splits_dir))


if __name__ == "__main__":
    main()
