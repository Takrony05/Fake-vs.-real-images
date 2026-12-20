"""Add average precision and per-class accuracy to the shared results and plot experiment C.

`common/evaluate.py` (Person 1) writes accuracy/precision/recall/F1/confusion
matrix/ROC-AUC. The Ojha et al. paper reports average precision (AP), and its
"sink class" claim is about REAL vs. FAKE accuracy separately. Both are derived
here from the existing `results/<method>__<dataset>.json` and
`results/<method>__<dataset>_preds.csv` files, without editing `common/`.

Outputs:
    results/metrics_extended.csv        one row per method x dataset
    figures/clip_real_vs_fake_extra.png REAL vs. FAKE accuracy on extra_test

Example:
    python clip/summarize_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from clip_utils import REPO_ROOT

DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"

METHOD_ORDER = [
    "random",
    "resnet50_noaug",
    "resnet50_aug",
    "handcrafted_lgbm",
    "handcrafted_svm",
    "cnn",
    "clip_linear",
    "clip_knn",
]
DATASET_ORDER = [
    "cifake_test",
    "extra_test",
    "jpeg_q90",
    "jpeg_q70",
    "jpeg_q50",
    "blur_s0.5",
    "blur_s1.0",
    "blur_s1.5",
]


def _average_precision(preds_csv: Path) -> float | None:
    if not preds_csv.exists():
        return None
    df = pd.read_csv(preds_csv)
    if len(df) == 0 or df["label"].nunique() < 2:
        return None
    return float(average_precision_score(df["label"].astype(int), df["prob_fake"].astype(float)))


def build_extended_table(results_dir: Path) -> pd.DataFrame:
    """Read all results/*.json and derive AP + class-wise accuracies; write CSV."""
    rows: list[dict[str, object]] = []
    for json_path in sorted(results_dir.glob("*__*.json")):
        if json_path.name.endswith("_preds.json"):
            continue
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        method = str(data["method"])
        dataset = str(data["dataset"])
        cm = np.asarray(data["confusion_matrix"], dtype=float)
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        real_acc = float(tn / (tn + fp)) if (tn + fp) > 0 else None
        fake_acc = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        ap = _average_precision(results_dir / f"{method}__{dataset}_preds.csv")
        rows.append(
            {
                "method": method,
                "dataset": dataset,
                "n": int(data.get("num_samples", 0)),
                "accuracy": float(data["accuracy"]),
                "real_accuracy": real_acc,
                "fake_accuracy": fake_acc,
                "precision": float(data.get("precision", np.nan)),
                "recall": float(data.get("recall", np.nan)),
                "f1": float(data.get("f1", np.nan)),
                "roc_auc": data.get("roc_auc"),
                "average_precision": ap,
                "inference_time_per_image_ms": data.get("inference_time_per_image_ms"),
                "confusion_matrix": cm.astype(int).tolist(),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No results/<method>__<dataset>.json files found in {results_dir}")

    def _sort_key(frame: pd.DataFrame) -> pd.DataFrame:
        m_order = {m: i for i, m in enumerate(METHOD_ORDER)}
        d_order = {d: i for i, d in enumerate(DATASET_ORDER)}
        frame = frame.copy()
        frame["_m"] = frame["method"].map(lambda m: m_order.get(m, 99))
        frame["_d"] = frame["dataset"].map(lambda d: d_order.get(d, 99))
        return frame.sort_values(["_m", "method", "_d", "dataset"]).drop(columns=["_m", "_d"])

    df = _sort_key(df)
    out_csv = results_dir / "metrics_extended.csv"
    df.to_csv(out_csv, index=False)
    return df


def plot_real_vs_fake_extra(df: pd.DataFrame, figures_dir: Path) -> Path | None:
    """Grouped bar chart: REAL accuracy vs. FAKE accuracy on extra_test for every method."""
    sub = df[df["dataset"] == "extra_test"].copy()
    if sub.empty:
        print("[warn] no extra_test results yet; skipping clip_real_vs_fake_extra.png")
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] matplotlib unavailable: {exc}")
        return None

    sub = sub[sub["method"] != "random"]
    if sub.empty:
        return None
    x = np.arange(len(sub))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(sub) + 3), 4.3))
    ax.bar(x - width / 2, sub["real_accuracy"] * 100.0, width, label="REAL accuracy")
    ax.bar(x + width / 2, sub["fake_accuracy"] * 100.0, width, label="FAKE accuracy")
    for i, (r, f) in enumerate(zip(sub["real_accuracy"], sub["fake_accuracy"])):
        if pd.notna(r):
            ax.text(i - width / 2, r * 100.0 + 1.0, f"{r * 100:.0f}", ha="center", fontsize=8)
        if pd.notna(f):
            ax.text(i + width / 2, f * 100.0 + 1.0, f"{f * 100:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["method"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Extra test set (non-CIFAKE real + Midjourney fakes): REAL vs. FAKE accuracy")
    ax.axhline(50, color="gray", linestyle=":", linewidth=1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / "clip_real_vs_fake_extra.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarise results with AP and real/fake accuracy.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--figures-dir", default=str(DEFAULT_FIGURES_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    df = build_extended_table(results_dir)
    out_csv = results_dir / "metrics_extended.csv"
    print(f"Saved {out_csv} ({len(df)} method x dataset rows)")

    for dataset in ("extra_test", "cifake_test"):
        sub = df[df["dataset"] == dataset]
        if sub.empty:
            continue
        print(f"\n{dataset}: accuracy / real_acc / fake_acc / ROC-AUC / AP (percent)")
        for _, row in sub.iterrows():
            def pct(val):
                return "  n/a" if pd.isna(val) else f"{float(val) * 100:5.1f}"
            print(
                f"  {row['method']:<16} acc={pct(row['accuracy'])}  real={pct(row['real_accuracy'])}  "
                f"fake={pct(row['fake_accuracy'])}  auc={pct(row['roc_auc'])}  ap={pct(row['average_precision'])}"
            )
    plot_real_vs_fake_extra(df, figures_dir)


if __name__ == "__main__":
    main()
