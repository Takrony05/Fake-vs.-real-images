"""Step 6: parameter study on the validation split.

Full grid: HOG cell size {8, 4} x LBP {on, off} x DCT {on, off} = 8 feature settings.
For each setting we train LightGBM and the linear SVM with fixed hyperparameters
(the ones chosen in step 3) and score them on splits/val.csv. Test sets are not used.

To keep the study to about 30 minutes on a laptop it trains on a stratified
30,000-image subset of the train split (seed 42); use --max-train 0 for all 90,000.

Outputs:
    results/handcrafted_params.csv
    figures/handcrafted_params.png

Usage:
    python handcrafted/param_study.py
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline, make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hc_features import FeatureConfig  # noqa: E402
from train import SEED, load_features, subsample  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_lgbm() -> lgb.LGBMClassifier:
    """LightGBM with the step-3 settings (127 leaves, lr 0.05, early stopping on val)."""
    return lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=127,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=SEED, n_jobs=max(1, (os.cpu_count() or 2) // 2), verbose=-1,
    )


def make_svm() -> Pipeline:
    """Linear SVM with the step-3 setting (C = 0.1), sigmoid-calibrated."""
    svc = LinearSVC(C=0.1, dual=False, max_iter=5000, random_state=SEED)
    return make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, method="sigmoid", cv=3))


def label(cfg: FeatureConfig) -> str:
    """Readable name for a feature setting, e.g. 'HOG8 +LBP +DCT'."""
    return f"HOG{cfg.hog_cell}" + (" +LBP" if cfg.use_lbp else "") + (" +DCT" if cfg.use_dct else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-train", type=int, default=30000, help="Train subset size; 0 = full train split.")
    args = parser.parse_args()
    n_train = args.max_train or None

    rows = []
    for cell, use_lbp, use_dct in itertools.product([8, 4], [True, False], [True, False]):
        cfg = FeatureConfig(hog_cell=cell, use_lbp=use_lbp, use_dct=use_dct)
        Xtr, ytr = subsample(*load_features("train", cfg), n_train)
        Xva, yva = load_features("val", cfg)
        for name in ["lgbm", "svm"]:
            clf = make_lgbm() if name == "lgbm" else make_svm()
            t0 = time.perf_counter()
            if name == "lgbm":
                clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
            else:
                clf.fit(Xtr, ytr)
            secs = time.perf_counter() - t0
            p = clf.predict_proba(Xva)[:, 1]
            row = {"setting": label(cfg), "hog_cell": cell, "lbp": use_lbp, "dct": use_dct,
                   "n_features": Xtr.shape[1], "model": f"handcrafted_{name}", "n_train": len(ytr),
                   "val_accuracy": round(float(accuracy_score(yva, p >= 0.5)), 4),
                   "val_roc_auc": round(float(roc_auc_score(yva, p)), 4), "train_seconds": round(secs, 1)}
            rows.append(row)
            print(row, flush=True)

    df = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "results" / "handcrafted_params.csv"
    df.to_csv(out_csv, index=False)

    # Grouped bar chart: one group per feature setting, one bar per model.
    settings = df["setting"].unique().tolist()
    x = np.arange(len(settings))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, (model, color) in enumerate([("handcrafted_lgbm", "#2a6fbb"), ("handcrafted_svm", "#e08a2c")]):
        acc = df[df.model == model].set_index("setting").loc[settings, "val_accuracy"] * 100
        bars = ax.bar(x + (i - 0.5) * 0.38, acc, 0.38, label=model.replace("handcrafted_", "").upper(), color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x, settings, rotation=20, ha="right")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(50, 100)
    ax.axhline(50, color="gray", lw=0.8)
    ax.set_title(f"Handcrafted features: parameter study on val ({df.n_train.iloc[0]:,} train images)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_png = REPO_ROOT / "figures" / "handcrafted_params.png"
    fig.savefig(out_png, dpi=150)
    print(f"Saved {out_csv.relative_to(REPO_ROOT)} and {out_png.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
