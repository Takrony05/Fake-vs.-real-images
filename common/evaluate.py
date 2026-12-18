"""Shared evaluation script for all Fake-vs-Real detection methods."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent

METHOD_TO_PREDICT: dict[str, Path] = {
    "random": REPO_ROOT / "common" / "random_predict.py",
    "resnet50_noaug": REPO_ROOT / "wang_resnet" / "predict.py",
    "resnet50_aug": REPO_ROOT / "wang_resnet" / "predict.py",
    "handcrafted_lgbm": REPO_ROOT / "handcrafted" / "predict.py",
    "handcrafted_svm": REPO_ROOT / "handcrafted" / "predict.py",
    "cnn": REPO_ROOT / "cnn" / "predict.py",
    "clip_linear": REPO_ROOT / "clip" / "predict.py",
    "clip_knn": REPO_ROOT / "clip" / "predict.py",
}


def get_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve DATA_DIR from argument, environment variable, or repo default."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return REPO_ROOT / "data"


def load_predict_module(predict_path: str | Path):
    """Load a method's predict.py by file path to avoid package name clashes."""
    path = Path(predict_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"predict.py not found at: {path}")
    spec = importlib.util.spec_from_file_location("method_predict_module", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def infer_dataset_name(split_csv: str | Path) -> str:
    """Infer standard dataset name from a split CSV filename."""
    stem = Path(split_csv).stem
    if stem == "test":
        return "cifake_test"
    return stem


def evaluate_method(
    method_name: str,
    split_csv: str | Path,
    model: Any,
    predict_batch_fn: Callable[[Any, list[Image.Image]], np.ndarray],
    dataset_name: str | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path = REPO_ROOT / "results",
    batch_size: int = 64,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a loaded model on a CSV split and write JSON + preds CSV."""
    split_path = Path(split_csv)
    df = pd.read_csv(split_path)
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Split CSV must contain 'path' and 'label': {split_path}")

    resolved_data_dir = get_data_dir(data_dir)
    resolved_dataset = dataset_name or infer_dataset_name(split_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = df["path"].tolist()
    labels = df["label"].astype(int).to_numpy()
    probs_list: list[np.ndarray] = []

    total_infer_time = 0.0
    for start in tqdm(range(0, len(paths), batch_size), desc=f"{method_name} @ {resolved_dataset}"):
        batch_paths = paths[start : start + batch_size]
        images: list[Image.Image] = []
        for rel_path in batch_paths:
            img_path = resolved_data_dir / rel_path
            with Image.open(img_path) as img:
                images.append(img.convert("RGB"))

        t0 = time.perf_counter()
        batch_probs = np.asarray(predict_batch_fn(model, images), dtype=np.float64)
        total_infer_time += time.perf_counter() - t0
        probs_list.append(batch_probs.reshape(-1))

    probs = np.concatenate(probs_list, axis=0)
    preds = (probs >= threshold).astype(int)

    n_samples = len(labels)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    roc_auc: float | None = None
    if len(np.unique(labels)) == 2:
        roc_auc = float(roc_auc_score(labels, probs))

    try:
        split_display = split_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        split_display = split_path.as_posix()

    metrics: dict[str, Any] = {
        "method": method_name,
        "dataset": resolved_dataset,
        "split": split_display,
        "num_samples": int(n_samples),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "inference_time_sec": float(total_infer_time),
        "inference_time_per_image_sec": float(total_infer_time / max(n_samples, 1)),
        "inference_time_per_image_ms": float((total_infer_time / max(n_samples, 1)) * 1000.0),
    }

    json_path = out_dir / f"{method_name}__{resolved_dataset}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    preds_df = pd.DataFrame(
        {
            "path": paths,
            "label": labels,
            "prob_fake": probs,
        }
    )
    preds_csv_path = out_dir / f"{method_name}__{resolved_dataset}_preds.csv"
    preds_df.to_csv(preds_csv_path, index=False)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Fake-vs-Real detector on a split CSV.")
    parser.add_argument("--method", required=True, help="Method name (e.g., random, resnet50_aug, cnn).")
    parser.add_argument("--split", required=True, help="Path to split CSV (e.g., splits/test.csv).")
    parser.add_argument("--dataset", default=None, help="Dataset name for output files (default: inferred from split).")
    parser.add_argument("--predict-path", default=None, help="Path to method's predict.py (auto-inferred if omitted).")
    parser.add_argument("--model-path", default=None, help="Optional weights/model path passed to load_model(path).")
    parser.add_argument("--data-dir", default=None, help="Override DATA_DIR.")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "results"), help="Directory for output JSON/CSV.")
    parser.add_argument("--batch-size", type=int, default=64, help="Evaluation batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict_path = (
        Path(args.predict_path)
        if args.predict_path is not None
        else METHOD_TO_PREDICT.get(args.method)
    )
    if predict_path is None:
        raise ValueError(
            f"Unknown method '{args.method}'. Provide --predict-path or use one of: {sorted(METHOD_TO_PREDICT)}"
        )

    module = load_predict_module(predict_path)
    model = module.load_model(args.model_path)
    metrics = evaluate_method(
        method_name=args.method,
        split_csv=args.split,
        model=model,
        predict_batch_fn=module.predict_batch,
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
