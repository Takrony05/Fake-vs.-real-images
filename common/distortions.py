"""Generate JPEG-compressed and Gaussian-blurred distorted test sets from cifake_test."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

from evaluate import REPO_ROOT, get_data_dir

JPEG_QUALITIES = [90, 70, 50]
BLUR_SIGMAS = [0.5, 1.0, 1.5]


def generate_distorted_sets(
    split_csv: str | Path = REPO_ROOT / "splits" / "test.csv",
    data_dir: str | Path | None = None,
    splits_dir: str | Path = REPO_ROOT / "splits",
) -> list[Path]:
    """Create jpeg_q{90,70,50} and blur_s{0.5,1.0,1.5} image folders and split CSVs."""
    resolved_data_dir = get_data_dir(data_dir)
    resolved_splits_dir = Path(splits_dir)
    resolved_splits_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(split_csv)
    created_csvs: list[Path] = []

    configs: list[tuple[str, str, float]] = [
        *[("jpeg", f"jpeg_q{q}", q) for q in JPEG_QUALITIES],
        *[("blur", f"blur_s{s}", s) for s in BLUR_SIGMAS],
    ]

    for kind, name, param in configs:
        out_root = resolved_data_dir / "distorted" / name
        rows: list[dict[str, object]] = []

        for rel_path, label in tqdm(
            zip(df["path"], df["label"]), total=len(df), desc=f"Building {name}"
        ):
            src_path = resolved_data_dir / rel_path
            class_name = "FAKE" if int(label) == 1 else "REAL"
            stem = Path(rel_path).stem

            if kind == "jpeg":
                dst_rel = Path("distorted") / name / class_name / f"{stem}.jpg"
                dst_path = resolved_data_dir / dst_rel
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(src_path) as img:
                    img.convert("RGB").save(dst_path, format="JPEG", quality=int(param))
            else:
                dst_rel = Path("distorted") / name / class_name / f"{stem}.png"
                dst_path = resolved_data_dir / dst_rel
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(src_path) as img:
                    blurred = img.convert("RGB").filter(
                        ImageFilter.GaussianBlur(radius=float(param))
                    )
                    blurred.save(dst_path, format="PNG")

            rows.append({"path": dst_rel.as_posix(), "label": int(label)})

        out_csv = resolved_splits_dir / f"{name}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        created_csvs.append(out_csv)

    return created_csvs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate distorted test sets from splits/test.csv.")
    parser.add_argument("--split", default=str(REPO_ROOT / "splits" / "test.csv"), help="Input test split CSV.")
    parser.add_argument("--data-dir", default=None, help="Override DATA_DIR.")
    parser.add_argument("--splits-dir", default=str(REPO_ROOT / "splits"), help="Output directory for split CSVs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csvs = generate_distorted_sets(
        split_csv=args.split,
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
    )
    for p in csvs:
        print(f"Created {p}")


if __name__ == "__main__":
    main()
