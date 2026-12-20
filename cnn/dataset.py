"""Dataset utilities for loading CIFAKE splits from CSV."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent

# Channel normalization constants (simple [0, 1] -> [-1, 1] scaling keeps inference trivial)
IMG_SIZE = 32
NORM_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
NORM_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def get_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve DATA_DIR from argument, environment variable, or repo default."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return REPO_ROOT / "data"


def preprocess_pil_image(image: Image.Image, img_size: int = IMG_SIZE) -> np.ndarray:
    """Convert a PIL image to a normalized CHW float32 array in [-1, 1]."""
    img = image.convert("RGB")
    if img.size != (img_size, img_size):
        img = img.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - NORM_MEAN) / NORM_STD
    return np.transpose(arr, (2, 0, 1))


def load_split_df(
    split_csv: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load a split CSV and optionally take a stratified subset."""
    df = pd.read_csv(split_csv)
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Split CSV must contain 'path' and 'label': {split_csv}")

    if max_samples is not None and max_samples < len(df):
        rng = np.random.default_rng(seed)
        per_class = max_samples // 2
        parts = []
        for label in sorted(df["label"].unique()):
            sub = df[df["label"] == label]
            n = min(len(sub), per_class)
            idx = rng.choice(len(sub), size=n, replace=False)
            parts.append(sub.iloc[idx])
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


class CifakeSplitDataset(Dataset):
    """PyTorch Dataset backed by a splits/*.csv file.

    When preload=True, all images are decoded into a compact uint8 NumPy array
    in RAM (90k x 32 x 32 x 3 is ~276 MB), which dramatically speeds up CPU training.
    """

    def __init__(
        self,
        split_csv: str | Path,
        data_dir: str | Path | None = None,
        img_size: int = IMG_SIZE,
        max_samples: int | None = None,
        seed: int = 42,
        augment: bool = False,
        preload: bool = False,
    ) -> None:
        self.data_dir = get_data_dir(data_dir)
        self.img_size = img_size
        self.augment = augment
        self.df = load_split_df(split_csv, max_samples=max_samples, seed=seed)
        self.paths: list[str] = self.df["path"].tolist()
        self.labels: np.ndarray = self.df["label"].astype(np.float32).to_numpy()
        self.images: np.ndarray | None = None

        if preload:
            n = len(self.paths)
            buf = np.empty((n, img_size, img_size, 3), dtype=np.uint8)
            for i, rel_path in enumerate(
                tqdm(self.paths, desc=f"Preloading {Path(split_csv).name}", leave=False)
            ):
                with Image.open(self.data_dir / rel_path) as img:
                    rgb = img.convert("RGB")
                    if rgb.size != (img_size, img_size):
                        rgb = rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
                    buf[i] = np.asarray(rgb, dtype=np.uint8)
            self.images = buf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.images is not None:
            arr = self.images[idx]
        else:
            with Image.open(self.data_dir / self.paths[idx]) as img:
                rgb = img.convert("RGB")
                if rgb.size != (self.img_size, self.img_size):
                    rgb = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
                arr = np.asarray(rgb, dtype=np.uint8)

        if self.augment and np.random.random() < 0.5:
            arr = arr[:, ::-1, :].copy()

        x = arr.astype(np.float32) / 255.0
        x = (x - NORM_MEAN) / NORM_STD
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x), torch.tensor(self.labels[idx], dtype=torch.float32)
