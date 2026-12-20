"""Generate Person 3 figures for the CIFAKE CNN model.

Creates:
    figures/cnn_training.png          (train/val loss and accuracy curves)
    figures/cnn_robustness.png        (CNN accuracy across JPEG & blur distortions)
    figures/cnn_confusion_matrix.png  (confusion matrices on cifake_test and extra_test)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# Paper reported peak accuracy (Bird & Lotfi, arXiv:2303.14126)
PAPER_ACC = 0.9298


def plot_training_curves(
    history_path: Path = RESULTS_DIR / "cnn_training_history.json",
    out_path: Path = FIGURES_DIR / "cnn_training.png",
) -> None:
    """Plot training and validation loss and accuracy curves."""
    with open(history_path, encoding="utf-8") as f:
        data = json.load(f)

    hist = data["history"]
    epochs = [h["epoch"] for h in hist]
    train_loss = [h["train_loss"] for h in hist]
    val_loss = [h["val_loss"] for h in hist]
    train_acc = [h["train_acc"] * 100.0 for h in hist]
    val_acc = [h["val_acc"] * 100.0 for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    ax1.plot(epochs, train_loss, marker="o", markersize=4, label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", markersize=4, label="Val Loss")
    ax1.set_title("CIFAKE CNN Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", markersize=4, label="Train Acc")
    ax2.plot(epochs, val_acc, marker="s", markersize=4, label="Val Acc")
    ax2.axhline(PAPER_ACC * 100.0, linestyle="--", color="tab:red", label="Paper (92.98%)")
    ax2.set_title("CIFAKE CNN Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    best_ep = data.get("best_epoch", epochs[-1])
    best_va = data.get("best_val_acc", max(val_acc) / 100.0) * 100.0
    fig.suptitle(
        f"CifakeCNN Training ({data['train_samples']:,} train, best val acc {best_va:.2f}% at epoch {best_ep})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def _load_metric(method: str, dataset: str) -> dict | None:
    p = RESULTS_DIR / f"{method}__{dataset}.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def plot_robustness(out_path: Path = FIGURES_DIR / "cnn_robustness.png") -> None:
    """Plot CNN accuracy across JPEG quality and Gaussian blur strengths."""
    jpeg_keys = ["cifake_test", "jpeg_q90", "jpeg_q70", "jpeg_q50"]
    jpeg_labels = ["Clean", "Q=90", "Q=70", "Q=50"]
    blur_keys = ["cifake_test", "blur_s0.5", "blur_s1.0", "blur_s1.5"]
    blur_labels = ["Clean", "s=0.5", "s=1.0", "s=1.5"]

    methods = [
        ("cnn", "CNN (ours)", "o"),
        ("resnet50_aug", "ResNet-50 (aug)", "s"),
        ("resnet50_noaug", "ResNet-50 (no aug)", "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)

    for method, label, marker in methods:
        j_vals = [_load_metric(method, k) for k in jpeg_keys]
        b_vals = [_load_metric(method, k) for k in blur_keys]
        if all(v is not None for v in j_vals):
            ax1.plot(
                jpeg_labels,
                [v["accuracy"] * 100.0 for v in j_vals],
                marker=marker,
                linewidth=2,
                label=label,
            )
        if all(v is not None for v in b_vals):
            ax2.plot(
                blur_labels,
                [v["accuracy"] * 100.0 for v in b_vals],
                marker=marker,
                linewidth=2,
                label=label,
            )

    ax1.set_title("Accuracy vs. JPEG Compression")
    ax1.set_xlabel("JPEG Quality")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(45, 102)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("Accuracy vs. Gaussian Blur")
    ax2.set_xlabel("Blur Sigma")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("Distortion Robustness: CifakeCNN vs. ResNet-50 Baselines", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_confusion_matrices(out_path: Path = FIGURES_DIR / "cnn_confusion_matrix.png") -> None:
    """Plot confusion matrices for cnn on cifake_test and extra_test."""
    datasets = [("cifake_test", "CIFAKE Test (n=20,000)"), ("extra_test", "Extra Test (n=200)")]
    loaded = [(title, _load_metric("cnn", key)) for key, title in datasets]
    loaded = [(t, m) for t, m in loaded if m is not None]
    if not loaded:
        print("No CNN evaluation JSONs found; skipping confusion matrix plot.")
        return

    fig, axes = plt.subplots(1, len(loaded), figsize=(5.0 * len(loaded), 4.2))
    if len(loaded) == 1:
        axes = [axes]

    for ax, (title, m) in zip(axes, loaded):
        cm = np.array(m["confusion_matrix"], dtype=int)
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["REAL (0)", "FAKE (1)"])
        ax.set_yticklabels(["REAL (0)", "FAKE (1)"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{title}\nAcc: {m['accuracy']*100:.2f}% | AUC: {m['roc_auc']:.4f}")

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    if (RESULTS_DIR / "cnn_training_history.json").exists():
        plot_training_curves()
    plot_robustness()
    plot_confusion_matrices()


if __name__ == "__main__":
    main()
