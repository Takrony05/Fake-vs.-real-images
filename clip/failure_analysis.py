"""Failure analysis for Person 4 (experiment F).

1. Picks the most confident misclassified images of one method/dataset and
   saves a labelled grid (`figures/clip_failures.png` for clip_linear on
   extra_test, otherwise `figures/clip_failures_<method>_<dataset>.png`).
2. For FAKE images, scores each one against the saved kNN banks (closest fake
   training image vs. closest real training image) and shows the fakes closest
   to / farthest from the fake bank (`figures/clip_fake_bank_extremes.png`),
   to test Ojha et al.'s observation that fakes near the fake bank look less
   realistic.

Examples (run from the repo root):
    python clip/failure_analysis.py --method clip_linear --dataset extra_test --k 10
    python clip/failure_analysis.py --method clip_linear --dataset cifake_test --k 10 --no-bank
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from clip_utils import (
    DEFAULT_MODELS_DIR,
    DEFAULT_SPLITS_DIR,
    REPO_ROOT,
    load_embeddings,
    resolve_data_dir,
)
from feature_transform import apply_feature_transform

DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"

DATASET_SPLIT_CSV = {
    "cifake_test": "test.csv",
    "extra_test": "extra_test.csv",
    "jpeg_q90": "jpeg_q90.csv",
    "jpeg_q70": "jpeg_q70.csv",
    "jpeg_q50": "jpeg_q50.csv",
    "blur_s0.5": "blur_s0.5.csv",
    "blur_s1.0": "blur_s1.0.csv",
    "blur_s1.5": "blur_s1.5.csv",
}
DATASET_CACHE_NAME = {"cifake_test": "test"}


def label_name(label: int) -> str:
    return "FAKE" if int(label) == 1 else "REAL"


def _plot_grid(
    paths: list[str],
    titles: list[str],
    data_dir: Path,
    ncols: int,
    out_path: Path,
    suptitle: str,
) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] matplotlib unavailable, skipping {out_path.name}: {exc}")
        return None

    n = len(paths)
    if n == 0:
        print("[warn] nothing to plot")
        return None
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.7 * nrows + 0.6), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        with Image.open(data_dir / paths[i]) as img:
            ax.imshow(np.asarray(img.convert("RGB")), interpolation="nearest")
        ax.set_title(titles[i], fontsize=8)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _extra_test_sources(splits_dir: Path) -> dict[str, str]:
    """Map extra_test paths to a short readable source label (CIFAR-100 class or generator)."""
    path = splits_dir / "extra_test_sources.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "source" not in df.columns:
        return {}
    labels: dict[str, str] = {}
    for _, r in df.iterrows():
        raw = str(r.get("source", ""))
        if "CIFAR100" in raw and "(" in raw:
            label = raw.split("(")[-1].rstrip(")")
        else:
            gen = str(r.get("generator", ""))
            label = gen.split(" (")[0] if gen and gen != "nan" else raw.split("[")[0]
        labels[str(r["path"])] = label
    return labels


def misclassification_analysis(
    preds: pd.DataFrame,
    method: str,
    dataset: str,
    data_dir: Path,
    splits_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    k: int,
    ncols: int,
    out_path: Path | None,
    sort_mode: str,
) -> None:
    """Save a CSV and a figure of the most confident misclassifications."""
    probs = preds["prob_fake"].astype(float).to_numpy()
    labels = preds["label"].astype(int).to_numpy()
    wrong = (probs >= 0.5).astype(int) != labels
    err = preds.loc[wrong].copy()
    err["margin"] = np.abs(err["prob_fake"].astype(float) - 0.5)
    if sort_mode == "borderline":
        err = err.sort_values("margin")
    else:
        err = err.sort_values("margin", ascending=False)
    err = err.head(k).reset_index(drop=True)
    err["pred"] = (err["prob_fake"] >= 0.5).astype(int)
    sources = _extra_test_sources(splits_dir) if dataset == "extra_test" else {}
    err["source"] = [sources.get(str(p), "") for p in err["path"]]

    csv_path = results_dir / f"clip_failures_{method}_{dataset}.csv"
    err.to_csv(csv_path, index=False)
    print(f"Misclassified {int(wrong.sum())}/{len(preds)} on {dataset} ({method}); saved top {len(err)} -> {csv_path}")

    if out_path is None:
        out_path = figures_dir / (
            "clip_failures.png" if (method == "clip_linear" and dataset == "extra_test")
            else f"clip_failures_{method}_{dataset}.png"
        )
    titles = []
    for _, row in err.iterrows():
        src = f"\n{row['source']}" if row["source"] else ""
        titles.append(f"true {label_name(row['label'])} -> {label_name(row['pred'])}\np={float(row['prob_fake']):.3f}{src}")
    saved = _plot_grid(err["path"].tolist(), titles, data_dir, ncols, out_path,
                       f"Most confident mistakes: {method} on {dataset}")
    if saved:
        print(f"Saved {saved}")
    # Print a short textual summary for the report.
    for _, row in err.iterrows():
        print(f"  {row['path']:<38} true={label_name(row['label'])} pred={label_name(row['pred'])} p={float(row['prob_fake']):.3f}")


def bank_extremes_analysis(
    dataset: str,
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    knn_model_path: Path,
    n_extremes: int,
) -> None:
    """Rank fakes by their margin to the fake vs. real kNN bank; plot both extremes."""
    if not knn_model_path.exists():
        print(f"[warn] kNN model not found at {knn_model_path}; skipping bank analysis.")
        return
    card = joblib.load(knn_model_path)
    if card.get("type") != "knn":
        print(f"[warn] {knn_model_path} is not a kNN card; skipping bank analysis.")
        return
    rule = str(card.get("score_rule", "bank_topk" if int(card.get("k", 1)) == 1 else "vote"))
    if rule not in {"bank_topk", "nearest_bank"} or "real_bank" not in card or "fake_bank" not in card:
        print(f"[warn] {knn_model_path} has no separate class banks (rule={rule!r}); skipping bank analysis.")
        return
    kk = int(card.get("k", 1))
    tag = card["model_tag"]
    cache_name = DATASET_CACHE_NAME.get(dataset, dataset)
    try:
        emb, rows, _ = load_embeddings(models_dir, tag, cache_name)
    except FileNotFoundError as exc:
        print(f"[warn] {exc}; skipping bank analysis.")
        return

    emb = np.asarray(emb, dtype=np.float32)
    transformed = apply_feature_transform(card, emb)
    real_bank = np.asarray(card["real_bank"], dtype=np.float32)
    fake_bank = np.asarray(card["fake_bank"], dtype=np.float32)

    sim_real = np.empty(len(transformed), dtype=np.float32)
    sim_fake = np.empty(len(transformed), dtype=np.float32)
    for s in range(0, len(transformed), 1024):
        q = transformed[s : s + 1024]
        sims_real = q @ real_bank.T
        sims_fake = q @ fake_bank.T
        if kk == 1:
            sim_real[s : s + 1024] = sims_real.max(axis=1)
            sim_fake[s : s + 1024] = sims_fake.max(axis=1)
        else:
            sim_real[s : s + 1024] = np.partition(sims_real, sims_real.shape[1] - kk, axis=1)[:, -kk:].mean(axis=1)
            sim_fake[s : s + 1024] = np.partition(sims_fake, sims_fake.shape[1] - kk, axis=1)[:, -kk:].mean(axis=1)
    df = rows.copy()
    df["sim_real"] = sim_real
    df["sim_fake"] = sim_fake
    df["margin"] = sim_fake - sim_real
    df["pred"] = (df["margin"] > 0).astype(int)
    out_csv = results_dir / f"clip_fake_bank_scores_{dataset}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved per-image bank scores -> {out_csv}")

    fakes = df[df["label"].astype(int) == 1].sort_values("margin").reset_index(drop=True)
    if fakes.empty:
        return
    real_margins = df.loc[df["label"].astype(int) == 0, "margin"]
    print(
        f"Fakes only: mean margin (sim_fake - sim_real) = {fakes['margin'].mean():.4f}; "
        f"predicted FAKE = {int(fakes['pred'].sum())}/{len(fakes)}"
        + (f" | REAL images mean margin = {real_margins.mean():.4f}" if len(real_margins) else "")
    )

    lo = fakes.head(n_extremes)
    hi = fakes.tail(n_extremes).iloc[::-1]
    paths = lo["path"].tolist() + hi["path"].tolist()
    titles = [
        f"closer to REAL bank\nmargin={m:+.3f}" for m in lo["margin"]
    ] + [
        f"closer to FAKE bank\nmargin={m:+.3f}" for m in hi["margin"]
    ]
    out_png = figures_dir / "clip_fake_bank_extremes.png"
    saved = _plot_grid(
        paths,
        titles,
        data_dir,
        ncols=n_extremes,
        out_path=out_png,
        suptitle=(
            f"FAKE images ({dataset}): left = {n_extremes} closest to REAL bank, "
            f"right = {n_extremes} closest to FAKE bank"
        ),
    )
    if saved:
        print(f"Saved {saved}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Failure analysis for CLIP detectors.")
    parser.add_argument("--method", default="clip_linear")
    parser.add_argument("--dataset", default="extra_test")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--figures-dir", default=str(DEFAULT_FIGURES_DIR))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--knn-model", default=str(DEFAULT_MODELS_DIR / "clip_knn.joblib"))
    parser.add_argument("--k", type=int, default=10, help="Number of misclassified images to show.")
    parser.add_argument("--ncols", type=int, default=5)
    parser.add_argument("--n-extremes", type=int, default=5, help="Fakes closest/farthest from the fake bank.")
    parser.add_argument("--sort", choices=["confident", "borderline"], default="confident")
    parser.add_argument("--out", default=None, help="Output PNG path for the misclassification grid.")
    parser.add_argument("--no-bank", action="store_true", help="Skip the kNN bank-distance analysis.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    models_dir = Path(args.models_dir)
    splits_dir = Path(args.splits_dir)
    data_dir = resolve_data_dir(args.data_dir)

    preds_csv = results_dir / f"{args.method}__{args.dataset}_preds.csv"
    if not preds_csv.exists():
        raise FileNotFoundError(f"Predictions not found: {preds_csv}. Run common/evaluate.py first.")
    preds = pd.read_csv(preds_csv)

    misclassification_analysis(
        preds=preds,
        method=args.method,
        dataset=args.dataset,
        data_dir=data_dir,
        splits_dir=splits_dir,
        results_dir=results_dir,
        figures_dir=figures_dir,
        k=args.k,
        ncols=args.ncols,
        out_path=Path(args.out) if args.out else None,
        sort_mode=args.sort,
    )
    if not args.no_bank:
        bank_extremes_analysis(
            dataset=args.dataset,
            data_dir=data_dir,
            models_dir=models_dir,
            results_dir=results_dir,
            figures_dir=figures_dir,
            knn_model_path=Path(args.knn_model),
            n_extremes=args.n_extremes,
        )


if __name__ == "__main__":
    main()
