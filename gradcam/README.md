# Grad-CAM on the CIFAKE CNN (`gradcam/`) — Person 5

Explains the predictions of Person 3's small CNN (`cnn/`) with Grad-CAM (Selvaraju et al., ICCV 2017), following the explainability part of Bird & Lotfi (CIFAKE, IEEE Access 2024).

## How it works (`gradcam/cam.py`)

- The CNN outputs one logit `z`, with `sigmoid(z) = P(FAKE)`.
- To explain **FAKE** we backpropagate `+z`; to explain **REAL** we backpropagate `-z`. By default we explain the **predicted** class.
- Target layer: the output of the last block **after** BatchNorm and ReLU, before the final max-pool (`128 x 8 x 8`). These are the activations the classifier actually uses, the standard Grad-CAM choice (`--layer post_relu`, the default).
- Grad-CAM map = `ReLU( sum_k  mean(dScore/dA_k) * A_k )`, normalised to `[0, 1]` and upsampled from `8x8` to `32x32` with bilinear interpolation.

**Limitation:** the map is only `8x8`, so each cell covers a `4x4` pixel patch of the `32x32` image. The heatmaps show coarse regions, not pixel-level artifacts.

## Commands

```bash
# 1. Download models/cnn.pt (Drive link in report/person3_handoff.md) and prepare data (see the root README).
# 2. CIFAKE test set: grid of 10 REAL + 10 FAKE, errors, mean maps, statistics on 2,000 images
python gradcam/run_gradcam.py --model-path models/cnn.pt

# 3. Same on the extra test set (Midjourney fakes), with a different file prefix
python gradcam/run_gradcam.py --model-path models/cnn.pt --split splits/extra_test.csv --prefix gradcam_extra --n-stats 200

# 4. Compare both target layers on the same 2,000 images (writes results/gradcam_layer_check.json)
python gradcam/check_layer.py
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

### Results (2,000 CIFAKE test images, seed 42, accuracy 96.6%)

| Group | n | Empty maps | `spread` | `centre_fraction` |
|---|---:|---:|---:|---:|
| REAL, predicted REAL | 970 | 0 | 0.23 | 0.42 |
| REAL, predicted FAKE | 30 | 0 | 0.11 | 0.27 |
| FAKE, predicted REAL | 38 | 0 | 0.18 | 0.38 |
| FAKE, predicted FAKE | 962 | 0 | 0.15 | 0.26 |

Every prediction gets a non-empty map. When the CNN says REAL, the evidence sits on the object near the centre of the image (`0.42` vs `0.25` for a uniform map). When it says FAKE, the maps are focused (about 15% of cells) but scattered over the image, often on edges, background or odd patches, with a centre share close to uniform (`0.26`). So the CNN finds positive evidence for both classes.

### Correction: our first target layer

Our first version read the maps from `net.conv3`, the raw convolution output **before** BatchNorm and ReLU. That gave 706 empty maps out of 1,008 REAL predictions and a 42% spread on correct fakes, and we read it as "the CNN looks for signs of fake and says REAL when it finds none". That reading was wrong: the empty maps came from the layer choice, not from the model. Before BatchNorm and ReLU the activations are not the ones the classifier sees, so their gradients do not describe its decision. `gradcam/check_layer.py` reruns both layers on the same 2,000 images; `results/gradcam_layer_check.json` has the side-by-side numbers (the `conv3` row reproduces our first results exactly). `--layer conv3` still reproduces the old figures.

`centre_fraction` and `spread` let us check the paper's qualitative Grad-CAM claims with numbers instead of a few hand-picked pictures.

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
