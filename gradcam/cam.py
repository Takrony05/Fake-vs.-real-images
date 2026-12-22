"""Grad-CAM for the single-logit real-vs-fake classifiers in this repo.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization" (ICCV 2017).

All our models output one logit z, with sigmoid(z) = P(FAKE). The class score
used for Grad-CAM is therefore:

* FAKE explanation: score = +z  (regions that push the image towards FAKE)
* REAL explanation: score = -z  (regions that push the image towards REAL)

By default we explain the predicted class, which is what the CIFAKE paper
(Bird & Lotfi, 2024) visualises.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass
class CamResult:
    cam: np.ndarray  # (H, W) heatmap in [0, 1], upsampled to the input size
    cam_raw: np.ndarray  # (h, w) heatmap at the target layer's resolution, in [0, 1]
    prob_fake: float
    explained_class: str  # "FAKE" or "REAL"


class GradCAM:
    """Grad-CAM with forward/backward hooks on one convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module, spatial: int | None = None) -> None:
        """``spatial``: for a module used several times in forward (the CNN's shared ReLU),
        keep only the call whose output is ``spatial`` x ``spatial``."""
        self.model = model
        self.target_layer = target_layer
        self.spatial = spatial
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        if spatial is None:
            self._handles = [
                target_layer.register_forward_hook(self._save_acts),
                target_layer.register_full_backward_hook(self._save_grads),
            ]
        else:
            self._handles = [target_layer.register_forward_hook(self._save_acts_filtered)]

    def _save_acts(self, _module, _inp, out) -> None:
        self._acts = out.detach()

    def _save_acts_filtered(self, _module, _inp, out) -> None:
        if out.shape[-1] == self.spatial and out.requires_grad:
            self._acts = out.detach().clone()
            out.register_hook(lambda g: setattr(self, "_grads", g.detach()))

    def _save_grads(self, _module, _grad_in, grad_out) -> None:
        self._grads = grad_out[0].detach()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    def __call__(self, x: torch.Tensor, target: str = "predicted") -> list[CamResult]:
        """Compute Grad-CAM for a batch ``x`` of shape (B, 3, H, W).

        ``target`` is "predicted", "fake" or "real".
        """
        if target not in {"predicted", "fake", "real"}:
            raise ValueError(f"target must be predicted|fake|real, got {target!r}")

        self.model.eval()
        x = x.clone().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x).reshape(-1)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        if target == "fake":
            sign = torch.ones_like(logits)
        elif target == "real":
            sign = -torch.ones_like(logits)
        else:
            sign = torch.where(logits >= 0, 1.0, -1.0).to(logits.dtype)

        # Each sample's score only depends on its own activations, so summing
        # gives per-sample gradients in one backward pass.
        (logits * sign).sum().backward()

        acts, grads = self._acts, self._grads
        if acts is None or grads is None:
            raise RuntimeError("Hooks did not fire; is target_layer part of model.forward?")

        weights = grads.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cams = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (B, 1, h, w)
        cams_up = F.interpolate(cams, size=x.shape[-2:], mode="bilinear", align_corners=False)

        results = []
        signs = sign.detach().cpu().numpy()
        for i in range(x.shape[0]):
            raw = _normalise(cams[i, 0].cpu().numpy())
            up = _normalise(cams_up[i, 0].cpu().numpy())
            results.append(
                CamResult(
                    cam=up,
                    cam_raw=raw,
                    prob_fake=float(probs[i]),
                    explained_class="FAKE" if signs[i] > 0 else "REAL",
                )
            )
        return results


def _normalise(cam: np.ndarray) -> np.ndarray:
    cam = cam - cam.min()
    peak = cam.max()
    return cam / peak if peak > 1e-12 else np.zeros_like(cam)


def colorize(cam: np.ndarray, cmap: str = "jet") -> np.ndarray:
    """Map a [0, 1] heatmap to an (H, W, 3) uint8 RGB image."""
    import matplotlib

    rgba = matplotlib.colormaps[cmap](cam)
    return (rgba[..., :3] * 255).astype(np.uint8)


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45, size: int | None = None) -> Image.Image:
    """Blend a heatmap over an RGB image. ``size`` upsamples both for display."""
    img = image.convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.Resampling.NEAREST)
    heat = Image.fromarray(colorize(cam)).resize(img.size, Image.Resampling.BILINEAR)
    return Image.blend(img, heat, alpha)


def cnn_gradcam(bundle: dict, images: list[Image.Image], target: str = "predicted", layer: str = "post_relu") -> list[CamResult]:
    """Grad-CAM on the CIFAKE CNN loaded with ``cnn.predict.load_model``.

    ``layer``: "post_relu" (default) = block 3 after BatchNorm + ReLU, before the max-pool:
    the activations the classifier actually uses, the standard Grad-CAM choice.
    "conv3" = raw conv3 output before BatchNorm and ReLU, kept only to reproduce our first
    (incorrect) figures, see gradcam/README.md."""
    from cnn.dataset import preprocess_pil_image

    net = bundle["net"]
    device = bundle["device"]
    img_size = bundle["img_size"]
    batch = np.stack([preprocess_pil_image(im, img_size=img_size) for im in images], axis=0)
    x = torch.from_numpy(batch).to(device)
    if layer == "conv3":
        with GradCAM(net, net.get_target_layer()) as gc:
            return gc(x, target=target)
    if layer != "post_relu":
        raise ValueError(f"layer must be conv3|post_relu, got {layer!r}")
    inplace, net.relu.inplace = net.relu.inplace, False  # so the hooked output is not overwritten
    try:
        with GradCAM(net, net.relu, spatial=8) as gc:
            return gc(x, target=target)
    finally:
        net.relu.inplace = inplace
