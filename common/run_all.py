"""Run evaluation for all available methods across all datasets and build results/summary.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluate import (
    METHOD_TO_PREDICT,
    REPO_ROOT,
    evaluate_method,
    get_data_dir,
    load_predict_module,
)

DATASET_SPLITS: list[tuple[str, str]] = [
    ("cifake_test", "splits/test.csv"),
    ("extra_test", "splits/extra_test.csv"),
    ("jpeg_q90", "splits/jpeg_q90.csv"),
    ("jpeg_q70", "splits/jpeg_q70.csv"),
    ("jpeg_q50", "splits/jpeg_q50.csv"),
    ("blur_s0.5", "splits/blur_s0.5.csv"),
    ("blur_s1.0", "splits/blur_s1.0.csv"),
    ("blur_s1.5", "splits/blur_s1.5.csv"),
]

DEFAULT_MODEL_PATHS: dict[str, Path | None] = {
    "random": None,
    "resnet50_noaug": REPO_ROOT / "models" / "resnet50_noaug.pt",
    "resnet50_aug": REPO_ROOT / "models" / "resnet50_aug.pt",
    "handcrafted_lgbm": REPO_ROOT / "models" / "handcrafted_lgbm.joblib",
    "handcrafted_svm": REPO_ROOT / "models" / "handcrafted_svm.joblib",
    "cnn": REPO_ROOT / "models" / "cnn.pt",
    "clip_linear": REPO_ROOT / "models" / "clip_linear.joblib",
    "clip_knn": REPO_ROOT / "models" / "clip_knn.joblib",
}


def build_summary(results_dir: Path) -> Path:
    """Aggregate accuracy from results/<method>__<dataset>.json into results/summary.csv."""
    methods = list(METHOD_TO_PREDICT.keys())
    datasets = [ds for ds, _ in DATASET_SPLITS]

    rows: list[dict[str, object]] = []
    for method in methods:
        row: dict[str, object] = {"method": method}
        for ds in datasets:
            json_path = results_dir / f"{method}__{ds}.json"
            if json_path.exists():
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)
                row[ds] = round(float(data["accuracy"]), 4)
            else:
                row[ds] = None
        rows.append(row)

    summary_path = results_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    return summary_path


def run_all(
    data_dir: str | Path | None = None,
    output_dir: str | Path = REPO_ROOT / "results",
    batch_size: int = 64,
    skip_existing: bool = False,
) -> None:
    resolved_data_dir = get_data_dir(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    available_datasets: list[tuple[str, Path]] = []
    missing_datasets: list[str] = []
    for ds_name, rel_csv in DATASET_SPLITS:
        csv_path = REPO_ROOT / rel_csv
        if csv_path.exists():
            available_datasets.append((ds_name, csv_path))
        else:
            missing_datasets.append(f"{ds_name} ({rel_csv} missing)")

    skipped_methods: list[str] = []
    for method, predict_path in METHOD_TO_PREDICT.items():
        if not predict_path.exists():
            skipped_methods.append(f"{method} ({predict_path.relative_to(REPO_ROOT)} missing)")
            continue

        model_path = DEFAULT_MODEL_PATHS.get(method)
        if model_path is not None and not model_path.exists():
            skipped_methods.append(f"{method} ({model_path.relative_to(REPO_ROOT)} missing)")
            continue

        try:
            module = load_predict_module(predict_path)
            model = module.load_model(str(model_path) if model_path else None)
        except Exception as exc:
            skipped_methods.append(f"{method} (load failed: {exc})")
            continue

        for ds_name, csv_path in available_datasets:
            json_path = out_dir / f"{method}__{ds_name}.json"
            if skip_existing and json_path.exists():
                print(f"[skip existing] {method} @ {ds_name}")
                continue
            if method == "random":
                model = module.load_model(None)
            evaluate_method(
                method_name=method,
                split_csv=csv_path,
                model=model,
                predict_batch_fn=module.predict_batch,
                dataset_name=ds_name,
                data_dir=resolved_data_dir,
                output_dir=out_dir,
                batch_size=batch_size,
            )

    summary_path = build_summary(out_dir)
    print(f"\nSaved summary table -> {summary_path}")
    if skipped_methods:
        print("Skipped methods:")
        for item in skipped_methods:
            print(f"  - {item}")
    if missing_datasets:
        print("Missing datasets:")
        for item in missing_datasets:
            print(f"  - {item}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate all available methods and build results/summary.csv.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        skip_existing=args.skip_existing,
    )
