"""Check whether the Grad-CAM findings depend on where the maps are read.

Our first Grad-CAM version read the maps from conv3's raw output, before BatchNorm
and ReLU. The current default reads them after BatchNorm + ReLU, before the max-pool.
This script computes both, independently of gradcam/cam.py, on the same 2,000 CIFAKE
test images (seed 42) and writes the statistics to results/gradcam_layer_check.json.

    python gradcam/check_layer.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from cnn.dataset import preprocess_pil_image  # noqa: E402
from cnn.predict import load_model  # noqa: E402
from gradcam.run_gradcam import centre_fraction, get_data_dir, load_images, peak_spread  # noqa: E402

LABELS = {0: "REAL", 1: "FAKE"}


def cams_at(net, x: torch.Tensor, where: str) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM for the predicted class at conv3 output ('conv3') or after bn3+ReLU ('post_relu')."""
    net.eval()
    h = net.pool(net.relu(net.bn1(net.conv1(x))))
    h = net.pool(net.relu(net.bn2(net.conv2(h))))
    c = net.conv3(h)
    a = F.relu(net.bn3(c))
    target = c if where == "conv3" else a
    target.retain_grad()
    logits = net.classifier(net.pool(a)).squeeze(1)
    sign = torch.where(logits >= 0, 1.0, -1.0)
    (logits * sign).sum().backward()
    w = target.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * target).sum(dim=1)).detach().numpy()  # (B, 8, 8)
    return cam, torch.sigmoid(logits).detach().numpy()


def normalise(cam: np.ndarray) -> np.ndarray:
    cam = cam - cam.min()
    return cam / cam.max() if cam.max() > 1e-12 else np.zeros_like(cam)


def main() -> None:
    bundle = load_model(str(REPO_ROOT / "models" / "cnn.pt"))
    net = bundle["net"]
    df = pd.read_csv(REPO_ROOT / "splits" / "test.csv")
    sample = pd.concat([df[df["label"] == y].sample(n=1000, random_state=42) for y in (0, 1)], ignore_index=True)
    images = load_images(sample, get_data_dir(None))
    labels = sample["label"].astype(int).values
    out = {"n_images": len(labels), "seed": 42, "versions": {}}
    for where in ("conv3", "post_relu"):
        cams, probs = [], []
        for i in range(0, len(images), 256):
            x = torch.from_numpy(np.stack([preprocess_pil_image(im, img_size=bundle["img_size"]) for im in images[i : i + 256]]))
            c, p = cams_at(net, x, where)
            cams += [normalise(m) for m in c]
            probs += list(p)
        preds = (np.array(probs) >= 0.5).astype(int)
        groups = {}
        for y in (0, 1):
            for p in (0, 1):
                idx = np.nonzero((labels == y) & (preds == p))[0]
                if len(idx) == 0:
                    continue
                n_empty = int(sum(cams[i].max() <= 0 for i in idx))
                groups[f"true {LABELS[y]} / pred {LABELS[p]}"] = {
                    "n": int(len(idx)), "n_empty_maps": n_empty,
                    "centre_fraction_mean": float(np.nanmean([centre_fraction(cams[i]) for i in idx])) if n_empty < len(idx) else None,
                    "spread_mean": float(np.mean([peak_spread(cams[i]) for i in idx])),
                    "spread_mean_non_empty": float(np.mean([peak_spread(cams[i]) for i in idx if cams[i].max() > 0])) if n_empty < len(idx) else None,
                }
        out["versions"][where] = {"accuracy": float((preds == labels).mean()), "groups": groups}
        print(where, json.dumps(groups, indent=1))
    out["note"] = ("conv3 = conv3 output before BatchNorm and ReLU (our first, incorrect choice); post_relu = after bn3 + ReLU, "
                   "before the max-pool. Empty map = all zero after Grad-CAM's own ReLU. spread = share of 8x8 cells >= half the peak.")
    (REPO_ROOT / "results" / "gradcam_layer_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
