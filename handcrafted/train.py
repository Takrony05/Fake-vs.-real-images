"""Step 3: train LightGBM and a linear SVM on cached handcrafted features.

Tuning uses only splits/val.csv features. The final models are fitted on the
train split only; the test sets are never loaded here.

- LightGBM: learning rate 0.05 (as in the paper), up to 1000 trees with early
  stopping on val, num_leaves chosen from a small grid by val accuracy.
- Linear SVM: StandardScaler + LinearSVC (no kernel), C chosen on val. Probabilities
  come from Platt (sigmoid) calibration with 3-fold CV on the train split.

Outputs:
    models/handcrafted_lgbm.joblib, models/handcrafted_svm.joblib
    results/handcrafted_training.json  (val scores, chosen params, train/inference times)

Usage:
    python handcrafted/train.py                         # both models, full train set
    python handcrafted/train.py --models lgbm --max-train 5000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hc_features import FeatureConfig, extract_features  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"
SEED = 42

# Column layout of the cached "hog8_lbp_dct" block: [HOG 8x8 | LBP | DCT]
MAIN_SLICES = {"hog8": slice(0, 324), "lbp": slice(324, 334), "dct": slice(334, 526)}


def load_features(split: str, cfg: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    """Assemble the feature matrix for a config from the cached blocks (same column order as extract_features)."""
    main = np.load(MODELS_DIR / f"handcrafted_features_{split}_hog8_lbp_dct.npy", mmap_mode="r")
    parts = []
    if cfg.use_hog:
        if cfg.hog_cell == 8:
            parts.append(main[:, MAIN_SLICES["hog8"]])
        elif cfg.hog_cell == 4:
            parts.append(np.load(MODELS_DIR / f"handcrafted_features_{split}_hog4.npy", mmap_mode="r"))
        else:
            raise ValueError(f"No cached HOG block for cell size {cfg.hog_cell}")
    if cfg.use_lbp:
        parts.append(main[:, MAIN_SLICES["lbp"]])
    if cfg.use_dct:
        parts.append(main[:, MAIN_SLICES["dct"]])
    X = np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)
    y = np.load(MODELS_DIR / f"handcrafted_labels_{split}.npy").astype(int)
    return X, y


def subsample(X: np.ndarray, y: np.ndarray, n: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Stratified random subset of n rows (seed 42); returns inputs unchanged if n is None."""
    if n is None or n >= len(y):
        return X, y
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n // 2, replace=False) for c in (0, 1)])
    idx.sort()
    return X[idx], y[idx]


def train_lgbm(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
    leaves_grid: tuple[int, ...] = (31, 63, 127), verbose: bool = True,
) -> tuple[lgb.LGBMClassifier, dict]:
    """Pick num_leaves on val (early stopping on val); return (best_model, log)."""
    trials = []
    best = None
    for leaves in leaves_grid:
        clf = lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.05, num_leaves=leaves,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=SEED, n_jobs=max(1, (os.cpu_count() or 2) // 2), verbose=-1,
        )
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        secs = time.perf_counter() - t0
        p = clf.predict_proba(Xva)[:, 1]
        trial = {"num_leaves": leaves, "best_iteration": int(clf.best_iteration_),
                 "val_accuracy": float(accuracy_score(yva, p >= 0.5)),
                 "val_roc_auc": float(roc_auc_score(yva, p)), "train_seconds": round(secs, 2)}
        trials.append(trial)
        if verbose:
            print(f"  LGBM {trial}")
        if best is None or trial["val_accuracy"] > best[1]["val_accuracy"]:
            best = (clf, trial)
    return best[0], {"chosen": best[1], "trials": trials}


def train_svm(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
    c_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0), verbose: bool = True,
) -> tuple[Pipeline, dict]:
    """Pick C on val; return (best calibrated pipeline, log)."""
    trials = []
    best = None
    for C in c_grid:
        svc = LinearSVC(C=C, dual=False, max_iter=5000, random_state=SEED)
        clf = make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, method="sigmoid", cv=3))
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        secs = time.perf_counter() - t0
        p = clf.predict_proba(Xva)[:, 1]
        trial = {"C": C, "val_accuracy": float(accuracy_score(yva, p >= 0.5)),
                 "val_roc_auc": float(roc_auc_score(yva, p)), "train_seconds": round(secs, 2)}
        trials.append(trial)
        if verbose:
            print(f"  SVM  {trial}")
        if best is None or trial["val_accuracy"] > best[1]["val_accuracy"]:
            best = (clf, trial)
    return best[0], {"chosen": best[1], "trials": trials}


def time_inference(clf: object, cfg: FeatureConfig, n: int = 1000) -> dict:
    """End-to-end single-process time per image (feature extraction + classifier) on n val images."""
    df = pd.read_csv(REPO_ROOT / "splits" / "val.csv").sample(n=n, random_state=SEED)
    data_dir = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data"))
    images = []
    for rel in df["path"]:
        with Image.open(data_dir / rel) as img:
            images.append(img.convert("RGB"))
    t0 = time.perf_counter()
    X = np.stack([extract_features(im, cfg) for im in images])
    t_feat = time.perf_counter() - t0
    t0 = time.perf_counter()
    clf.predict_proba(X)
    t_clf = time.perf_counter() - t0
    return {"n_images": n, "feature_ms_per_image": round(1000 * t_feat / n, 4),
            "classifier_ms_per_image": round(1000 * t_clf / n, 4),
            "total_ms_per_image": round(1000 * (t_feat + t_clf) / n, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["lgbm", "svm"], choices=["lgbm", "svm"])
    parser.add_argument("--max-train", type=int, default=None, help="Stratified train subset size (seed 42).")
    args = parser.parse_args()

    cfg = FeatureConfig()  # HOG 8x8 + LBP + DCT
    Xtr, ytr = subsample(*load_features("train", cfg), args.max_train)
    Xva, yva = load_features("val", cfg)
    print(f"Train {Xtr.shape}, val {Xva.shape}, features: {cfg.name()}")

    log_path = RESULTS_DIR / "handcrafted_training.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    RESULTS_DIR.mkdir(exist_ok=True)

    for kind in args.models:
        print(f"Training {kind} ...")
        t0 = time.perf_counter()
        clf, info = (train_lgbm if kind == "lgbm" else train_svm)(Xtr, ytr, Xva, yva)
        info["total_tuning_seconds"] = round(time.perf_counter() - t0, 2)
        info["final_fit_seconds"] = info["chosen"]["train_seconds"]
        info["n_train"] = int(len(ytr))
        info["n_val"] = int(len(yva))
        info["feature_config"] = cfg.to_dict()
        info["inference"] = time_inference(clf, cfg)
        out = MODELS_DIR / f"handcrafted_{kind}.joblib"
        joblib.dump({"kind": kind, "classifier": clf, "feature_config": cfg.to_dict()}, out)
        log[f"handcrafted_{kind}"] = info
        log_path.write_text(json.dumps(log, indent=2))
        print(f"  chosen: {info['chosen']}\n  inference: {info['inference']}\n  saved -> {out.relative_to(REPO_ROOT)}")

    print(f"Training log -> {log_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
