"""Run Grad-CAM on the CIFAKE CNN and save figures and summary statistics.

Outputs (defaults):
    figures/gradcam_grid.png        10 REAL + 10 FAKE test images with overlays
    figures/gradcam_errors.png      misclassified test images with overlays
    figures/gradcam_mean_maps.png   average heatmap per (true class, predicted class)
    results/gradcam_stats.json      where the heatmaps put their mass, per class

Usage:
    python gradcam/run_gradcam.py --model-path models/cnn.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gradcam.cam import cnn_gradcam, colorize  # noqa: E402

LABELS = {0: "REAL", 1: "FAKE"}


def get_data_dir(data_dir: str | None) -> Path:
    import os

    if data_dir:
        return Path(data_dir)
    return Path(os.environ.get("DATA_DIR", REPO_ROOT / "data"))


def load_images(df: pd.DataFrame, data_dir: Path) -> list[Image.Image]:
    return [Image.open(data_dir / p).convert("RGB") for p in df["path"]]


def run_cams(bundle: dict, images: list[Image.Image], batch_size: int = 256, layer: str = "post_relu"):
    out = []
    for i in range(0, len(images), batch_size):
        out.extend(cnn_gradcam(bundle, images[i : i + batch_size], layer=layer))
    return out


def centre_fraction(cam_raw: np.ndarray) -> float:
    """Share of heatmap mass inside the central half (by side) of the map."""
    h, w = cam_raw.shape
    total = cam_raw.sum()
    if total <= 1e-12:
        return float("nan")
    t, l = h // 4, w // 4
    return float(cam_raw[t : h - t, l : w - l].sum() / total)


def peak_spread(cam_raw: np.ndarray) -> float:
    """Share of cells above half the peak; small = focused, large = diffuse."""
    return float((cam_raw >= 0.5).mean())


def plot_grid(images, cams, labels, path: Path, title: str, cols: int = 10) -> None:
    import matplotlib.pyplot as plt

    n = len(images)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 1.5, rows * 3.3))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (img, res, y) in enumerate(zip(images, cams, labels)):
        r, c = (i // cols) * 2, i % cols
        big = img.resize((128, 128), Image.Resampling.NEAREST)
        heat = Image.fromarray(colorize(res.cam)).resize((128, 128), Image.Resampling.BILINEAR)
        axes[r, c].imshow(big)
        axes[r, c].set_title(f"true {LABELS[y]}\nP(fake)={res.prob_fake:.2f}", fontsize=7)
        axes[r + 1, c].imshow(Image.blend(big, heat, 0.45))
        axes[r + 1, c].set_title(f"explains {res.explained_class}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mean_maps(groups: dict[str, list[np.ndarray]], path: Path) -> None:
    import matplotlib.pyplot as plt

    keys = [k for k in groups if groups[k]]
    fig, axes = plt.subplots(1, len(keys), figsize=(3 * len(keys), 3.2))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        mean = np.mean(groups[k], axis=0)
        ax.imshow(mean, cmap="jet", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{k}\n(n={len(groups[k])})", fontsize=9)
        ax.axis("off")
    fig.suptitle("Mean Grad-CAM at conv3 (8x8), by true / predicted class", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default=str(REPO_ROOT / "models" / "cnn.pt"))
    parser.add_argument("--split", default=str(REPO_ROOT / "splits" / "test.csv"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--n-per-class", type=int, default=10, help="images per class in the grid figure")
    parser.add_argument("--n-stats", type=int, default=2000, help="images (balanced) for the statistics")
    parser.add_argument("--n-errors", type=int, default=10)
    parser.add_argument("--figures-dir", default=str(REPO_ROOT / "figures"))
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--prefix", default="gradcam", help="file name prefix, e.g. gradcam_extra for extra_test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layer", default="post_relu", choices=["post_relu", "conv3"],
                        help="post_relu = block 3 after BatchNorm + ReLU (default); conv3 = raw conv3 output, our first incorrect choice")
    args = parser.parse_args()

    from cnn.predict import load_model

    bundle = load_model(args.model_path)
    data_dir = get_data_dir(args.data_dir)
    figures_dir, results_dir = Path(args.figures_dir), Path(args.results_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.split)
    per_class = min(args.n_stats // 2, df["label"].value_counts().min())
    sample = pd.concat(
        [df[df["label"] == y].sample(n=per_class, random_state=args.seed) for y in (0, 1)],
        ignore_index=True,
    )
    images = load_images(sample, data_dir)
    labels = sample["label"].astype(int).tolist()
    cams = run_cams(bundle, images, layer=args.layer)
    preds = [int(r.prob_fake >= 0.5) for r in cams]

    # 1) Grid: first n correct-or-not images of each class, in sample order.
    grid_idx = []
    for y in (0, 1):
        grid_idx += [i for i, lab in enumerate(labels) if lab == y][: args.n_per_class]
    plot_grid(
        [images[i] for i in grid_idx],
        [cams[i] for i in grid_idx],
        [labels[i] for i in grid_idx],
        figures_dir / f"{args.prefix}_grid.png",
        f"Grad-CAM on the CIFAKE CNN ({Path(args.split).name}): top row REAL, bottom row FAKE",
    )

    # 2) Errors.
    err_idx = [i for i in range(len(labels)) if preds[i] != labels[i]][: args.n_errors]
    if err_idx:
        plot_grid(
            [images[i] for i in err_idx],
            [cams[i] for i in err_idx],
            [labels[i] for i in err_idx],
            figures_dir / f"{args.prefix}_errors.png",
            "Grad-CAM on misclassified images",
        )

    # 3) Mean maps and statistics per (true, predicted) group.
    groups: dict[str, list[np.ndarray]] = {}
    stats: dict[str, dict[str, float]] = {}
    for y in (0, 1):
        for p in (0, 1):
            key = f"true {LABELS[y]} / pred {LABELS[p]}"
            idx = [i for i in range(len(labels)) if labels[i] == y and preds[i] == p]
            groups[key] = [cams[i].cam_raw for i in idx]
            if idx:
                n_empty = sum(1 for i in idx if cams[i].cam_raw.max() <= 0)
                stats[key] = {
                    "n": len(idx),
                    "n_empty_maps": n_empty,
                    "n_maps_in_centre_stats": len(idx) - n_empty,
                    "centre_fraction_mean": float(np.nanmean([centre_fraction(cams[i].cam_raw) for i in idx])),
                    "spread_mean": float(np.mean([peak_spread(cams[i].cam_raw) for i in idx])),
                    "prob_fake_mean": float(np.mean([cams[i].prob_fake for i in idx])),
                }
    plot_mean_maps(groups, figures_dir / f"{args.prefix}_mean_maps.png")

    summary = {
        "model_path": str(args.model_path),
        "split": str(args.split),
        "n_images": len(labels),
        "seed": args.seed,
        "target_layer": "conv3 (128 x 8 x 8)" if args.layer == "conv3" else "block 3 after BatchNorm + ReLU, before max-pool (128 x 8 x 8)",
        "explained_class": "predicted",
        "accuracy_on_sample": float(np.mean(np.array(preds) == np.array(labels))),
        "centre_fraction_uniform_baseline": 0.25,
        "groups": stats,
        "notes": (
            "centre_fraction = share of heatmap mass in the central 4x4 of the 8x8 map "
            "(0.25 if the heatmap were uniform). spread = share of cells >= half the peak. "
            "Empty maps (all zero after the ReLU) have no centre_fraction and are left out of its mean, "
            "so check n_maps_in_centre_stats before reading it: a mean over a handful of maps is not a finding."
        ),
    }
    out = results_dir / f"{args.prefix}_stats.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved figures to {figures_dir} and stats to {out}")


if __name__ == "__main__":
    main()
