# Grad-CAM on the CIFAKE CNN (`gradcam/`) — Person 5

Explains the predictions of Person 3's small CNN (`cnn/`) with Grad-CAM (Selvaraju et al., ICCV 2017), following the explainability part of Bird & Lotfi (CIFAKE, IEEE Access 2024).

## How it works (`gradcam/cam.py`)

- The CNN outputs one logit `z`, with `sigmoid(z) = P(FAKE)`.
- To explain **FAKE** we backpropagate `+z`; to explain **REAL** we backpropagate `-z`. By default we explain the **predicted** class.
- Target layer: `net.conv3` (the last convolution, `128 x 8 x 8` before the final max-pool).
- Grad-CAM map = `ReLU( sum_k  mean(dScore/dA_k) * A_k )`, normalised to `[0, 1]` and upsampled from `8x8` to `32x32` with bilinear interpolation.

**Limitation:** the map is only `8x8`, so each cell covers a `4x4` pixel patch of the `32x32` image. The heatmaps show coarse regions, not pixel-level artifacts.

## Commands

```bash
# 1. Download models/cnn.pt (Drive link in report/person3_handoff.md) and prepare data (see the root README).
# 2. CIFAKE test set: grid of 10 REAL + 10 FAKE, errors, mean maps, statistics on 2,000 images
python gradcam/run_gradcam.py --model-path models/cnn.pt

# 3. Same on the extra test set (Midjourney fakes), with a different file prefix
python gradcam/run_gradcam.py --model-path models/cnn.pt --split splits/extra_test.csv --prefix gradcam_extra --n-stats 200
```

Set `DATA_DIR` if your data folder is not `./data`. Runs on CPU in about a minute.

## Outputs

| File | Content |
|---|---|
| `figures/gradcam_grid.png` | 10 REAL and 10 FAKE test images, each with its Grad-CAM overlay and `P(fake)` |
| `figures/gradcam_errors.png` | Misclassified images with overlays |
| `figures/gradcam_mean_maps.png` | Average `8x8` heatmap for each (true class, predicted class) group |
| `results/gradcam_stats.json` | Per group: count, mean `P(fake)`, `centre_fraction` and `spread` |

- `centre_fraction`: share of heatmap mass in the central `4x4` cells of the `8x8` map. A uniform map gives `0.25`. Above `0.25` means the model looks at the centre, where the CIFAR object usually is. Below `0.25` means it looks at the background and borders.
- `spread`: share of cells at or above half the peak. Small means a focused map, large means a diffuse one.

**Empty maps when explaining REAL.** Most maps for images the CNN calls REAL are all zero (706 of 1,008 in the 2,000-image sample; 0 of 992 for images called FAKE). This is how Grad-CAM works, not a bug. The map is `ReLU(sum_k w_k A_k)`, which keeps only regions that push the score up. This CNN seems to say "REAL" mainly when fake features are missing, so no region pushes `-z` up and the ReLU zeroes the whole map. Empty maps are left out of the `centre_fraction` mean, and `results/gradcam_stats.json` reports `n_empty_maps` and `n_maps_in_centre_stats` for each group. For example, the `0.81` centre share for fakes predicted REAL comes from only 5 non-empty maps out of 38, so it is not a reliable finding. The FAKE explanations (no empty maps) are the ones to read.

These two numbers let us check the paper's qualitative Grad-CAM claims with numbers instead of a few hand-picked pictures.

## Using it from Python

```python
from PIL import Image
from cnn.predict import load_model
from gradcam.cam import cnn_gradcam, overlay

bundle = load_model("models/cnn.pt")
img = Image.open("some_image.png").convert("RGB")
res = cnn_gradcam(bundle, [img])[0]  # res.cam (32x32), res.prob_fake, res.explained_class
overlay(img.resize((32, 32)), res.cam, size=256).save("cam.png")
```
