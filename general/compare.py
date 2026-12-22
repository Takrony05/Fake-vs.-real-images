"""Compare two general-photo models on the same held-out images.

Uses the current splits/general_test.csv (which keeps every earlier test image) and
the cached CLIP features. Prints accuracy per generator, how often each model is
unsure (score between 0.35 and 0.65), and how many AI images each one misses.
Writes results/general_compare_<old>_vs_<new>.json.

    python general/compare.py --old models/general_clip_v1.joblib --new models/general_clip_v2.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pack_model import unpack

ROOT = Path(__file__).resolve().parents[1]
LOW, HIGH = 0.35, 0.65


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    firm = (p <= LOW) | (p >= HIGH)
    return {"n": int(len(y)), "accuracy": float(((p >= 0.5) == y).mean()),
            "unsure_rate": float(1 - firm.mean()),
            "firm_accuracy": float(((p[firm] >= 0.5) == y[firm]).mean()) if firm.any() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--first-test", default="splits/general_test_v1.csv", help="the original held-out set, also reported on its own")
    a = ap.parse_args()

    z = np.load(ROOT / "models" / "general_emb_ViT-B-32_openai.npz")
    cache = dict(zip(z["paths"].tolist(), z["feats"]))
    te = pd.read_csv(ROOT / "splits" / "general_test.csv")
    first = set(pd.read_csv(ROOT / a.first_test).path)
    X = np.stack([cache[p] for p in te.path])
    y = te.label.values
    groups = {"all": np.ones(len(te), bool), "original test set": te.path.isin(first).values,
              "new test images": ~te.path.isin(first).values, "all real": y == 0, "all AI": y == 1}
    groups.update({f"gen: {g}": (te.generator == g).values for g in sorted(te.generator.unique())})

    out = {}
    for name, path in (("old", a.old), ("new", a.new)):
        p = unpack(joblib.load(ROOT / path))["clf"].predict_proba(X)[:, 1]
        out[name] = {g: summary(y[m], p[m]) for g, m in groups.items() if m.any()}
        out[name]["ai_missed"] = int(((p < 0.5) & (y == 1)).sum())
        out[name]["real_flagged"] = int(((p >= 0.5) & (y == 0)).sum())

    print(f"{'group':48s} {'n':>5s}  old acc / unsure   new acc / unsure")
    for g in out["old"]:
        if isinstance(out["old"][g], dict):
            o, n = out["old"][g], out["new"][g]
            print(f"{g:48s} {o['n']:5d}  {o['accuracy']:.3f} / {o['unsure_rate']:.3f}     {n['accuracy']:.3f} / {n['unsure_rate']:.3f}")
    for k in ("ai_missed", "real_flagged"):
        print(f"{k}: old {out['old'][k]}  new {out['new'][k]}")
    tag = f"{Path(a.old).stem}_vs_{Path(a.new).stem}"
    (ROOT / "results" / f"general_compare_{tag}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
