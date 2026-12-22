"""Re-score a saved general-photo model on the held-out sets from the cached CLIP features.

Writes results/general_clip__{general_test,cifake_test_2k,extra_test}.json for the
given model file (used after packing the model for Drive). The sets are the same
ones general/train.py uses.

    python general/evaluate_card.py models/general_clip.joblib
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "general"))
from pack_model import unpack  # noqa: E402


def main() -> None:
    model_path = Path(sys.argv[1])
    clf = unpack(joblib.load(model_path))["clf"]
    z = np.load(ROOT / "models" / "general_emb_ViT-B-32_openai.npz")
    cache = dict(zip(z["paths"].tolist(), z["feats"]))
    sets = {
        "general_test": pd.read_csv(ROOT / "splits" / "general_test.csv"),
        "cifake_test_2k": pd.read_csv(ROOT / "splits" / "test.csv").groupby("label").sample(1000, random_state=42),
        "extra_test": pd.read_csv(ROOT / "splits" / "extra_test.csv"),
    }
    for name, df in sets.items():
        y = df.label.values
        p = clf.predict_proba(np.stack([cache[q] for q in df.path]))[:, 1]
        res = {"method": "general_clip", "dataset": name, "model_file": model_path.name,
               "accuracy": float(accuracy_score(y, p >= 0.5)), "roc_auc": float(roc_auc_score(y, p)), "num_samples": int(len(y))}
        if name == "general_test":
            res["per_generator"] = {g: float(accuracy_score(y[m], p[m] >= 0.5)) for g in df.generator.unique() for m in [(df.generator == g).values]}
        (ROOT / "results" / f"general_clip__{name}.json").write_text(json.dumps(res, indent=2))
        print(name, f"{res['accuracy']:.4f}", f"auc {res['roc_auc']:.4f}", res["num_samples"])


if __name__ == "__main__":
    main()
