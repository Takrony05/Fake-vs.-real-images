"""Pack models/general_clip.joblib into a smaller file for sharing on Drive.

The calibrated SVM holds three SVMs (one per calibration fold) whose support
vectors overlap. We store every distinct support vector once, in half precision, plus an index
per SVM, and compress with xz (about 3.6 MB instead of 21 MB). general/predict.py
unpacks it on load. Half precision changed 1 of 19,104 cached predictions.

    python general/pack_model.py models/general_clip.joblib models/general_clip_packed.joblib
"""

from __future__ import annotations

import copy
import sys

import joblib
import numpy as np


def pack(card: dict) -> dict:
    out = copy.deepcopy(card)
    ests = [cc.estimator for cc in out["clf"].calibrated_classifiers_]
    allsv = np.concatenate([e.support_vectors_ for e in ests]).astype(np.float16)
    bank, inverse = np.unique(allsv, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    idx, start = [], 0
    for e in ests:
        n = len(e.support_vectors_)
        idx.append(inverse[start : start + n].astype(np.int32))
        start += n
        e.support_vectors_ = None
    out["sv_bank"], out["sv_index"] = bank, idx
    return out


def unpack(card: dict) -> dict:
    """Inverse of pack(); a no-op for an unpacked card."""
    if "sv_bank" not in card:
        return card
    for cc, ix in zip(card["clf"].calibrated_classifiers_, card["sv_index"]):
        cc.estimator.support_vectors_ = card["sv_bank"][ix].astype(np.float64)
    del card["sv_bank"], card["sv_index"]
    return card


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    joblib.dump(pack(joblib.load(src)), dst, compress=("xz", 9))
    print(f"wrote {dst}")
