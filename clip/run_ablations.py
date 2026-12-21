"""Run Person 4's cached-feature ablations (experiments A and D) without re-encoding images.

Needs cached embeddings for `train`, `val`, and ideally `test` and `extra_test`
(see clip/extract_embeddings.py). All model selection (k for kNN, C for the
linear probe) uses `splits/val.csv` only; `test` and `extra_test` are only
reported.

Writes:
    results/clip_knn_k_sweep.csv        experiment A: k = 1, 3, 5, 9
    results/clip_train_size_sweep.csv   experiment D: 1k / 5k / 20k / full train
    figures/clip_knn_k_sweep.png        (if matplotlib is available)
    figures/clip_data_size.png          (if matplotlib is available)

Example:
    python clip/run_ablations.py --model ViT-L-14
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from clip_utils import (
    DEFAULT_MODELS_DIR,
    REPO_ROOT,
    load_embeddings,
    model_tag,
    stratified_subsample_indices,
)
from embed import DEFAULT_MODEL_NAME, DEFAULT_PRETRAINED
from feature_transform import (
    DEFAULT_WHITEN_EPS,
    FEATURE_TRANSFORMS,
    apply_feature_transform,
    fit_feature_transform,
)
from fit_linear import classification_metrics, fit_logistic, linear_probs
from knn import fit_knn, predict_proba

DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"

CACHED_SPLITS: list[tuple[str, str]] = [
    ("val", "splits/val.csv"),
    ("test", "splits/test.csv"),
    ("extra_test", "splits/extra_test.csv"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cached-embedding ablations for CLIP kNN / linear probe.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--figures-dir", default=str(DEFAULT_FIGURES_DIR))
    parser.add_argument("--train-name", default="train")
    parser.add_argument("--augment-name", default=None, help="Optional augmented training cache (e.g. train_aug) row-aligned with train.")
    parser.add_argument("--val-name", default="val")
    parser.add_argument("--ks", default="1,3,5,9")
    parser.add_argument("--sizes", default="1000,5000,20000,full")
    parser.add_argument("--Cs", default="0.01,0.1,1,10,100")
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--score-rule", choices=["vote", "bank_topk"], default=None)
    parser.add_argument("--aug-weight", type=float, default=1.0, help="Augmented-row weight for linear probe fits.")
    parser.add_argument("--skip-linear", action="store_true", help="Skip the (slower) linear-probe size sweep.")
    parser.add_argument("--skip-knn", action="store_true")
    parser.add_argument("--feature-transform", choices=FEATURE_TRANSFORMS, default="l2")
    parser.add_argument("--whiten-eps", type=float, default=DEFAULT_WHITEN_EPS)
    return parser.parse_args()


def load_eval_caches(models_dir: Path, tag: str, train_name: str, val_name: str):
    """Load val/test/extra_test embeddings; returns dicts and skipped names."""
    eval_emb: dict[str, np.ndarray] = {}
    eval_y: dict[str, np.ndarray] = {}
    skipped: list[str] = []

    for default_name, split_csv in CACHED_SPLITS:
        name = val_name if default_name == "val" else default_name
        try:
            emb, rows, _ = load_embeddings(models_dir, tag, name)
        except FileNotFoundError:
            skipped.append(name)
            continue
        eval_emb[default_name] = emb
        eval_y[default_name] = rows["label"].astype(int).to_numpy()
    if "val" not in eval_emb:
        raise FileNotFoundError(f"Cached val embeddings ('{val_name}') are required for model selection.")
    return eval_emb, eval_y, skipped


def score_split(emb: np.ndarray, labels: np.ndarray, prob_fn, prefix: str) -> dict[str, float]:
    """Compute classification metrics for one split and prefix the column names."""
    t0 = time.perf_counter()
    probs = prob_fn(emb)
    elapsed = time.perf_counter() - t0
    metrics = classification_metrics(labels, probs)
    out = {f"{prefix}_{key}": value for key, value in metrics.items()}
    out[f"{prefix}_score_sec"] = round(elapsed, 3)
    return out


def plot_k_sweep(df: pd.DataFrame, figures_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[warn] skipping k-sweep figure: {exc}")
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for col, label in [
        ("val_accuracy", "val"),
        ("test_accuracy", "cifake_test"),
        ("extra_test_accuracy", "extra_test"),
    ]:
        if col in df.columns and df[col].notna().any():
            ax.plot(df["k"], df[col] * 100.0, marker="o", label=label)
    ax.set_xlabel("k (number of neighbours; k=1 is the paper's nearest-bank rule)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("CLIP k-NN: accuracy vs. k")
    ax.set_xticks(df["k"].tolist())
    ax.grid(True, linestyle="--", alpha=0.4)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / "clip_knn_k_sweep.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_size_sweep(df: pd.DataFrame, figures_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[warn] skipping size-sweep figure: {exc}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    splits = [("test_accuracy", "cifake_test"), ("extra_test_accuracy", "extra_test")]
    for ax, (col, title) in zip(axes, splits):
        for clf_name, sub in df.groupby("classifier", sort=False):
            sub = sub.sort_values("n_train")
            if col in sub.columns and sub[col].notna().any():
                ax.plot(sub["n_train"], sub[col] * 100.0, marker="o", label=clf_name)
        ax.set_title(f"CLIP accuracy vs. training size ({title})")
        ax.set_xlabel("Training images used (stratified subset of train.csv)")
        ax.grid(True, linestyle="--", alpha=0.4)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / "clip_data_size.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tag = model_tag(args.model)
    train_emb, train_rows, _ = load_embeddings(models_dir, tag, args.train_name)
    y_train = train_rows["label"].astype(int).to_numpy()
    eval_emb, eval_y, skipped = load_eval_caches(models_dir, tag, args.train_name, args.val_name)
    aug_emb = None
    y_aug = None
    if args.augment_name:
        aug_emb, aug_rows, _ = load_embeddings(models_dir, tag, args.augment_name)
        if len(aug_rows) != len(train_rows) or not (
            aug_rows["path"].astype(str).tolist() == train_rows["path"].astype(str).tolist()
            and aug_rows["label"].astype(int).tolist() == train_rows["label"].astype(int).tolist()
        ):
            raise ValueError(f"Augmented cache '{args.augment_name}' is not row-aligned with '{args.train_name}'")
        y_aug = aug_rows["label"].astype(int).to_numpy()
    print(
        f"Ablations | model={args.model}/{args.pretrained} tag={tag} | train={len(y_train)} clean"
        + (f" + {len(y_aug)} augmented" if y_aug is not None else "")
        + f" | transform={args.feature_transform} | eval splits={list(eval_emb)} | skipped={skipped}"
    )

    ks = [int(k) for k in str(args.ks).split(",") if k.strip()]
    sizes_raw = [s.strip() for s in str(args.sizes).split(",") if s.strip()]
    sizes = [None if s == "full" else int(s) for s in sizes_raw]
    cs = [float(c) for c in str(args.Cs).split(",") if c.strip()]

    recommended_k = ks[0]
    if not args.skip_knn:
        rows_k: list[dict[str, object]] = []
        ft_full = fit_feature_transform(train_emb, args.feature_transform, args.whiten_eps)
        x_knn_full = train_emb if aug_emb is None else np.concatenate([train_emb, aug_emb], axis=0)
        y_knn_full = y_train if y_aug is None else np.concatenate([y_train, y_aug], axis=0)
        for k in ks:
            model = fit_knn(
                x_knn_full,
                y_knn_full,
                k=k,
                tau=args.tau,
                feature_transform=ft_full,
                score_rule=args.score_rule,
            )
            rec: dict[str, object] = {"k": k, "rule": model.get("score_rule")}
            if y_aug is not None:
                rec["n_train_total"] = int(len(y_knn_full))
            for split in eval_emb:
                rec.update(score_split(eval_emb[split], eval_y[split], lambda e, m=model: predict_proba(m, e), split))
            rows_k.append(rec)
            print(f"  knn k={k}: val_acc={rec['val_accuracy']:.4f}" + "".join(
                f" {split}_acc={rec[f'{split}_accuracy']:.4f}" for split in eval_emb if split != "val"
            ))
        df_k = pd.DataFrame(rows_k)
        # Choose k on val only (tie-break: val ROC-AUC, then smaller k).
        order = df_k.sort_values(["val_accuracy", "val_roc_auc", "k"], ascending=[False, False, True])
        recommended_k = int(order.iloc[0]["k"])
        df_k["chosen_on_val"] = df_k["k"] == recommended_k
        k_csv = results_dir / "clip_knn_k_sweep.csv"
        df_k.to_csv(k_csv, index=False)
        print(f"Saved {k_csv} | recommended k (val only) = {recommended_k}")
        plot_k_sweep(df_k, figures_dir)

    if args.skip_linear:
        print("Skipping train-size sweep (--skip-linear).")
        return

    rows_size: list[dict[str, object]] = []
    for size in sizes:
        keep = stratified_subsample_indices(y_train, size, seed=42)
        n_used = int(len(keep))
        label = "full" if size is None else str(n_used)
        print(f"Train size {label} ({n_used} clean images" + (f" + {n_used} augmented" if aug_emb is not None else "") + ")")
        clean_sub = train_emb[keep]
        y_clean_sub = y_train[keep]
        ft_sub = fit_feature_transform(clean_sub, args.feature_transform, args.whiten_eps)
        if aug_emb is not None:
            x_train_sub = np.concatenate([clean_sub, aug_emb[keep]], axis=0)
            y_train_sub = np.concatenate([y_clean_sub, y_aug[keep]], axis=0)
        else:
            x_train_sub, y_train_sub = clean_sub, y_clean_sub

        if not args.skip_knn:
            model = fit_knn(
                x_train_sub,
                y_train_sub,
                k=recommended_k,
                tau=args.tau,
                feature_transform=ft_sub,
                score_rule=args.score_rule,
            )
            rec: dict[str, object] = {
                "classifier": f"clip_knn(k={recommended_k})",
                "n_train": n_used,
                "n_train_total": int(len(y_train_sub)),
                "k": recommended_k,
            }
            for split in eval_emb:
                rec.update(score_split(eval_emb[split], eval_y[split], lambda e, m=model: predict_proba(m, e), split))
            rows_size.append(rec)
            print(f"  knn(k={recommended_k}): val_acc={rec['val_accuracy']:.4f}")

        x_train_t = apply_feature_transform({"feature_transform": ft_sub}, x_train_sub)
        eval_t = {split: apply_feature_transform({"feature_transform": ft_sub}, emb) for split, emb in eval_emb.items()}
        best_C = None
        best_key = None
        best_coef = None
        best_intercept = None
        weight_sub = None
        if aug_emb is not None and float(args.aug_weight) != 1.0:
            weight_sub = np.concatenate(
                [
                    np.ones(len(y_clean_sub), dtype=np.float32),
                    np.full(len(y_train_sub) - len(y_clean_sub), float(args.aug_weight), dtype=np.float32),
                ]
            )
        for C in cs:
            coef, intercept, _ = fit_logistic(
                x_train_t, y_train_sub, C=C, seed=42, sample_weight=weight_sub
            )
            val_metrics = classification_metrics(
                eval_y["val"], linear_probs(eval_t["val"], coef, intercept)
            )
            key = (val_metrics["roc_auc"], val_metrics["accuracy"])
            if best_key is None or key > best_key:
                best_key, best_C, best_coef, best_intercept = key, C, coef, intercept
        assert best_coef is not None and best_intercept is not None
        rec = {"classifier": "clip_linear", "n_train": n_used, "n_train_total": int(len(y_train_sub)), "C": best_C}
        for split in eval_emb:
            rec.update(
                score_split(
                    eval_t[split],
                    eval_y[split],
                    lambda e, c=best_coef, b=best_intercept: linear_probs(e, c, b),
                    split,
                )
            )
        rows_size.append(rec)
        print(f"  linear(C={best_C}): val_acc={rec['val_accuracy']:.4f}")

    df_size = pd.DataFrame(rows_size)
    size_csv = results_dir / "clip_train_size_sweep.csv"
    df_size.to_csv(size_csv, index=False)
    print(f"Saved {size_csv}")
    plot_size_sweep(df_size, figures_dir)


if __name__ == "__main__":
    main()
