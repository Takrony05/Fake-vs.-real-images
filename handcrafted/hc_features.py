"""Handcrafted feature extraction (HOG + LBP + DCT) for real-vs-fake detection.

Feature settings follow Sec. IV-B of "Handcrafted Feature Fusion for Reliable
Detection of AI-Generated Images" (arXiv 2601.19262):

- HOG:  grayscale, 9 orientations, 8x8-pixel cells, 2x2-cell blocks, L2-Hys.
- LBP:  uniform LBP with P=8 neighbours, radius R=1, normalized histogram.
- DCT:  2D DCT-II per RGB channel, keep the top-left 8x8 block of coefficients.

Images are used at their native 32x32 resolution (no resizing), like the paper.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
from skimage.feature import hog, local_binary_pattern
from tqdm import tqdm

IMG_SIZE = 32  # CIFAKE native resolution


@dataclass(frozen=True)
class FeatureConfig:
    """Which feature groups to use and their main parameters."""

    use_hog: bool = True
    use_lbp: bool = True
    use_dct: bool = True
    hog_cell: int = 8  # pixels per HOG cell (paper: 8)
    hog_orientations: int = 9
    lbp_points: int = 8
    lbp_radius: int = 1
    dct_k: int = 8  # keep top-left k x k DCT coefficients per channel

    def name(self) -> str:
        """Short string used in cache file names, e.g. 'hog8_lbp_dct'."""
        parts = []
        if self.use_hog:
            parts.append(f"hog{self.hog_cell}")
        if self.use_lbp:
            parts.append("lbp")
        if self.use_dct:
            parts.append("dct")
        return "_".join(parts)

    def to_dict(self) -> dict:
        """Plain dict of the settings (saved with each model)."""
        return asdict(self)


def _to_arrays(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb float32 HxWx3 in [0,1], gray float32 HxW in [0,1]) at 32x32."""
    img = image.convert("RGB")
    if img.size != (IMG_SIZE, IMG_SIZE):
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return rgb, gray


def hog_features(gray: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """HOG descriptor on the grayscale image."""
    return hog(
        gray,
        orientations=cfg.hog_orientations,
        pixels_per_cell=(cfg.hog_cell, cfg.hog_cell),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def lbp_features(gray: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Normalized histogram of uniform LBP codes (P + 2 bins)."""
    gray_u8 = (gray * 255).astype(np.uint8)
    codes = local_binary_pattern(gray_u8, cfg.lbp_points, cfg.lbp_radius, method="uniform")
    n_bins = cfg.lbp_points + 2
    hist, _ = np.histogram(codes, bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float32)


def dct_features(rgb: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Top-left k x k 2D DCT-II coefficients of each RGB channel."""
    k = cfg.dct_k
    coeffs = [dctn(rgb[:, :, c], type=2, norm="ortho")[:k, :k].ravel() for c in range(3)]
    return np.concatenate(coeffs).astype(np.float32)


def extract_features(image: Image.Image, cfg: FeatureConfig = FeatureConfig()) -> np.ndarray:
    """Return the concatenated feature vector for one image."""
    rgb, gray = _to_arrays(image)
    parts: list[np.ndarray] = []
    if cfg.use_hog:
        parts.append(hog_features(gray, cfg))
    if cfg.use_lbp:
        parts.append(lbp_features(gray, cfg))
    if cfg.use_dct:
        parts.append(dct_features(rgb, cfg))
    if not parts:
        raise ValueError("FeatureConfig must enable at least one feature group.")
    return np.concatenate(parts)


def feature_dim(cfg: FeatureConfig = FeatureConfig()) -> int:
    """Length of the feature vector for a config."""
    return int(extract_features(Image.new("RGB", (IMG_SIZE, IMG_SIZE)), cfg).shape[0])


def _extract_from_path(args: tuple[str, FeatureConfig]) -> np.ndarray:
    """Worker for extract_from_paths: open one image file and extract its features."""
    path, cfg = args
    with Image.open(path) as img:
        return extract_features(img, cfg)


def extract_from_paths(
    paths: list[str | Path],
    cfg: FeatureConfig = FeatureConfig(),
    workers: int = 0,
    desc: str = "features",
) -> np.ndarray:
    """Extract features for many image files, optionally with multiprocessing.

    workers=0 runs in the current process; workers>0 uses a process pool.
    Returns an array of shape (N, D), float32.
    """
    jobs = [(str(p), cfg) for p in paths]
    if workers and workers > 1:
        with Pool(workers) as pool:
            feats = list(tqdm(pool.imap(_extract_from_path, jobs, chunksize=256), total=len(jobs), desc=desc))
    else:
        feats = [_extract_from_path(j) for j in tqdm(jobs, desc=desc)]
    return np.stack(feats).astype(np.float32)
