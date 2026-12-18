"""Generate robustness and speed-vs-accuracy figures from results/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from evaluate import REPO_ROOT

JPEG_LEVELS = [("cifake_test", "Clean"), ("jpeg_q90", "Q=90"), ("jpeg_q70", "Q=70"), ("jpeg_q50", "Q=50")]
BLUR_LEVELS = [("cifake_test", "Clean"), ("blur_s0.5", "σ=0.5"), ("blur_s1.0", "σ=1.0"), ("blur_s1.5", "σ=1.5")]


def plot_robustness(summary_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot accuracy vs. JPEG quality and Gaussian blur sigma for all available methods."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    for _, row in summary_df.iterrows():
        method = str(row["method"])

        jpeg_x = [lbl for col, lbl in JPEG_LEVELS if pd.notna(row.get(col))]
        jpeg_y = [float(row[col]) * 100.0 for col, _ in JPEG_LEVELS if pd.notna(row.get(col))]
        if jpeg_y:
            axes[0].plot(jpeg_x, jpeg_y, marker="o", label=method)

        blur_x = [lbl for col, lbl in BLUR_LEVELS if pd.notna(row.get(col))]
        blur_y = [float(row[col]) * 100.0 for col, _ in BLUR_LEVELS if pd.notna(row.get(col))]
        if blur_y:
            axes[1].plot(blur_x, blur_y, marker="o", label=method)

    axes[0].set_title("Robustness to JPEG Compression")
    axes[0].set_xlabel("JPEG Quality")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("Robustness to Gaussian Blur")
    axes[1].set_xlabel("Blur Radius (σ)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    out_path = figures_dir / "robustness_plot.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_speed_vs_accuracy(results_dir: Path, figures_dir: Path) -> Path:
    """Plot inference time per image (ms) vs. cifake_test accuracy for all available methods."""
    points: list[tuple[str, float, float]] = []
    for json_path in sorted(results_dir.glob("*__cifake_test.json")):
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        points.append(
            (
                str(data["method"]),
                float(data["inference_time_per_image_ms"]),
                float(data["accuracy"]) * 100.0,
            )
        )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, ms, acc in points:
        ax.scatter(ms, acc, s=80)
        ax.annotate(method, (ms, acc), textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax.set_title("Speed vs. Accuracy on cifake_test")
    ax.set_xlabel("Inference Time per Image (ms)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    out_path = figures_dir / "speed_vs_accuracy.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate robustness and speed-vs-accuracy plots.")
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--figures-dir", default=str(REPO_ROOT / "figures"))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.csv not found at {summary_path}. Run common/run_all.py first.")

    summary_df = pd.read_csv(summary_path)
    p1 = plot_robustness(summary_df, figures_dir)
    p2 = plot_speed_vs_accuracy(results_dir, figures_dir)
    print(f"Saved {p1}")
    print(f"Saved {p2}")


if __name__ == "__main__":
    main()
