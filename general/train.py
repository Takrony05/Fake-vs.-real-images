"""Train our general-photo detector: a classifier on frozen CLIP image features.

Training mix: the full-size real/AI set from general/collect_data.py (80% train,
20% held out, stratified by generator, seed 42) plus a CIFAKE subset from
splits/train.csv, so the model still covers 32x32 CIFAKE images. Never trains on
extra_test or the demo samples. Writes models/general_clip.joblib,
splits/general_{train,test}.csv and results/general_clip__*.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "clip"), str(ROOT / "general")]
from common_prep import MODEL_NAME, PRETRAINED, normalise  # noqa: E402
from embed import embed_pil_images, get_encoder  # noqa: E402
from evaluate import get_data_dir  # noqa: E402

SEED = 42


def embed(enc, data_dir: Path, paths: list[str], cache: dict[str, np.ndarray], cache_file: Path) -> np.ndarray:
    """Embed images, reusing (and saving) cached features keyed by path."""
    todo = [p for p in dict.fromkeys(paths) if p not in cache]
    for i in range(0, len(todo), 256):
        chunk = todo[i : i + 256]
        feats = embed_pil_images(enc, [normalise(Image.open(data_dir / p)) for p in chunk], batch_size=32)
        cache.update(zip(chunk, feats))
        np.savez(cache_file, paths=np.array(list(cache)), feats=np.stack(list(cache.values())))
        print(f"  embedded {min(i + 256, len(todo))}/{len(todo)}", flush=True)
    return np.stack([cache[p] for p in paths])


def metrics(y, p) -> dict:
    return {"accuracy": float(accuracy_score(y, p >= 0.5)), "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None, "num_samples": int(len(y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cifake", type=int, default=4000, help="CIFAKE train images (half real, half fake)")
    ap.add_argument("--model-name", default=MODEL_NAME)
    ap.add_argument("--pretrained", default=PRETRAINED)
    ap.add_argument("--tag", default="", help="suffix for the saved model and result files, e.g. _vitl")
    ap.add_argument("--keep-split", default="", help="suffix of an earlier split (e.g. _v1) whose train/test sides are kept; only new images are split")
    a = ap.parse_args()
    data_dir = get_data_dir(None)

    gen = pd.read_csv(ROOT / "splits" / "general_sources.csv")
    if a.keep_split:
        # Images that were already split keep their side, so earlier test images are never trained on.
        old_tr = set(pd.read_csv(ROOT / "splits" / f"general_train{a.keep_split}.csv").path)
        old_te = set(pd.read_csv(ROOT / "splits" / f"general_test{a.keep_split}.csv").path)
        new = gen[~gen.path.isin(old_tr | old_te)]
        n_tr, n_te = train_test_split(new, test_size=0.2, random_state=SEED, stratify=new["label"].astype(str) + "_" + new["generator"])
        g_tr = pd.concat([gen[gen.path.isin(old_tr)], n_tr])
        g_te = pd.concat([gen[gen.path.isin(old_te)], n_te])
    else:
        strat = gen["label"].astype(str) + "_" + gen["generator"]
        g_tr, g_te = train_test_split(gen, test_size=0.2, random_state=SEED, stratify=strat)
    cif = pd.read_csv(ROOT / "splits" / "train.csv")
    cif = pd.concat([cif[cif.label == c].sample(a.n_cifake // 2, random_state=SEED) for c in (0, 1)])
    cif = cif.assign(source="cifake_train", generator=np.where(cif.label == 1, "SD 1.4 (CIFAKE)", "CIFAR-10"))
    cif_te = pd.read_csv(ROOT / "splits" / "test.csv").groupby("label").sample(1000, random_state=SEED)
    extra = pd.read_csv(ROOT / "splits" / "extra_test.csv")

    train = pd.concat([g_tr, cif])
    train.to_csv(ROOT / "splits" / "general_train.csv", index=False)
    g_te.to_csv(ROOT / "splits" / "general_test.csv", index=False)

    enc = get_encoder(a.model_name, a.pretrained)
    cache_file = ROOT / "models" / f"general_emb_{a.model_name}_{a.pretrained}.npz"
    cache: dict[str, np.ndarray] = {}
    if cache_file.exists():
        z = np.load(cache_file)
        cache = dict(zip(z["paths"].tolist(), z["feats"]))
    print("train", len(train)); Xtr = embed(enc, data_dir, train.path.tolist(), cache, cache_file)
    sets = {"general_test": g_te, "cifake_test_2k": cif_te, "extra_test": extra}
    X = {k: embed(enc, data_dir, v.path.tolist(), cache, cache_file) for k, v in sets.items()}

    # Pick the classifier on a validation slice of the training data only (never the test sets).
    Xa, Xv, ya, yv = train_test_split(Xtr, train.label.values, test_size=0.15, random_state=SEED, stratify=train.label.values)
    candidates = {f"logreg_C{C}": lambda C=C: LogisticRegression(C=C, max_iter=5000, class_weight="balanced") for C in (1, 10, 100)}
    candidates.update({f"svc_rbf_C{C}": lambda C=C: CalibratedClassifierCV(SVC(C=C, gamma="scale", class_weight="balanced"), cv=3) for C in (3, 10)})
    candidates["mlp_512"] = lambda: MLPClassifier((512,), alpha=1e-3, max_iter=300, early_stopping=True, random_state=SEED)
    scores = {}
    for name, make in candidates.items():
        scores[name] = float(accuracy_score(yv, make().fit(Xa, ya).predict(Xv)))
        print(f"  {name}: val acc {scores[name]:.4f}", flush=True)
    head = max(scores, key=scores.get)
    clf = candidates[head]().fit(Xtr, train.label.values)
    print(f"chosen head: {head} (val acc {scores[head]:.4f})")

    results = {}
    for k, df in sets.items():
        p = clf.predict_proba(X[k])[:, 1]
        results[k] = metrics(df.label.values, p)
        if k == "general_test":
            results[k]["per_generator"] = {
                g: float(accuracy_score(df.label.values[m], p[m] >= 0.5)) for g in df.generator.unique() for m in [(df.generator == g).values]
            }
        (ROOT / "results" / f"general_clip{a.tag}__{k}.json").write_text(json.dumps({"method": f"general_clip{a.tag}", "dataset": k, **results[k]}, indent=2))
    print(json.dumps(results, indent=2))

    joblib.dump({"type": "sklearn", "clf": clf, "head": head, "val_scores": scores,
                 "model_name": a.model_name, "pretrained": a.pretrained, "feature_norm": "l2", "preprocess": "general.common_prep.normalise",
                 "seed": SEED, "n_train": int(len(train)), "trained_on": ["splits/general_train.csv"], "results": results},
                ROOT / "models" / f"general_clip{a.tag}.joblib")
    print(f"saved models/general_clip{a.tag}.joblib")


if __name__ == "__main__":
    main()
