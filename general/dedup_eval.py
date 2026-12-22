"""Score general-photo models on a de-duplicated held-out set.

A test photo is dropped when some training photo is nearly identical to it: cosine
similarity of their CLIP ViT-B/32 features >= 0.95 (the same features the model uses).
Writes splits/general_test_clean.csv and results/general_clip__general_test_clean.json
(the original general_test results are kept), and compares old and new models on the
clean set.

    python general/dedup_eval.py --models models/general_clip_v1.joblib models/general_clip.joblib
"""

from __future__ import annotations

import argparse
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

LOW, HIGH = 0.35, 0.65


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["models/general_clip_v1.joblib", "models/general_clip.joblib"])
    ap.add_argument("--thr", type=float, default=0.95)
    a = ap.parse_args()
    z = np.load(ROOT / "models" / "general_emb_ViT-B-32_openai.npz")
    cache = dict(zip(z["paths"].tolist(), z["feats"]))
    tr = pd.read_csv(ROOT / "splits" / "general_train.csv")
    te = pd.read_csv(ROOT / "splits" / "general_test.csv")
    Xtr = np.stack([cache[p] for p in tr.path]).astype(np.float32)
    Xte = np.stack([cache[p] for p in te.path]).astype(np.float32)
    Xtr /= np.linalg.norm(Xtr, axis=1, keepdims=True)
    Xte /= np.linalg.norm(Xte, axis=1, keepdims=True)
    te["max_sim_train"] = (Xte @ Xtr.T).max(axis=1)
    clean = te[te.max_sim_train < a.thr].drop(columns="max_sim_train")
    print(f"test {len(te)} -> clean {len(clean)} (dropped {len(te) - len(clean)} with a training image at cosine >= {a.thr})")
    print("dropped by generator:", te[te.max_sim_train >= a.thr].generator.value_counts().to_dict())
    clean.to_csv(ROOT / "splits" / "general_test_clean.csv", index=False)

    y = clean.label.values
    X = np.stack([cache[p] for p in clean.path])
    for path in a.models:
        p = unpack(joblib.load(ROOT / path))["clf"].predict_proba(X)[:, 1]
        res = {"method": "general_clip", "dataset": "general_test_clean", "model_file": Path(path).name, "dedup_threshold": a.thr,
               "accuracy": float(accuracy_score(y, p >= 0.5)), "roc_auc": float(roc_auc_score(y, p)), "num_samples": int(len(y)),
               "unsure_rate": float(((p > LOW) & (p < HIGH)).mean()),
               "ai_missed": int(((p < 0.5) & (y == 1)).sum()), "real_flagged": int(((p >= 0.5) & (y == 0)).sum()),
               "per_generator": {g: float(accuracy_score(y[m], p[m] >= 0.5)) for g in sorted(clean.generator.unique()) for m in [(clean.generator == g).values]}}
        print(json.dumps(res, indent=1))
        if Path(path).name == "general_clip.joblib":
            (ROOT / "results" / "general_clip__general_test_clean.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
