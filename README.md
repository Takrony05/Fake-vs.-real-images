# Real vs. AI-Generated Image Detection (CSE 429 Final Project)

We compare four published approaches for detecting AI-generated images on **CIFAKE** plus a small cross-generator test set and distorted test sets. Every method is evaluated with the **same code and the same data split** so we can compare each paper's claims against our results.

- **Input:** one RGB image.
- **Output:** probability that the image is AI-generated (**FAKE**) in `[0, 1]`.
- **Labels:** `0 = REAL`, `1 = FAKE`. Positive class is **FAKE**; threshold is `0.5` on `prob_fake`.
- **Reproducibility:** all random seeds are `42`.

Full team instructions and per-person briefs are in [`AGENTS.md`](AGENTS.md).

## Current Results

Accuracy on all datasets from [`results/summary.csv`](results/summary.csv):

| Method | `cifake_test` | `extra_test` | `jpeg_q90` | `jpeg_q70` | `jpeg_q50` | `blur_s0.5` | `blur_s1.0` | `blur_s1.5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 49.54% | 51.00% | 49.54% | 49.54% | 49.54% | 49.54% | 49.54% | 49.54% |
| `resnet50_noaug` | 97.31% | 62.00% | 97.02% | 97.46% | 95.58% | 83.14% | 52.55% | 51.71% |
| `resnet50_aug` | 96.98% | 60.00% | 96.72% | 96.91% | 95.26% | 94.51% | 94.42% | 92.94% |
| `handcrafted_lgbm` | 90.35% | 54.50% | 90.21% | 90.30% | 89.32% | 87.86% | 84.91% | 80.32% |
| `handcrafted_svm` | 81.19% | 71.00% | 81.31% | 81.44% | 80.52% | 79.61% | 76.31% | 64.37% |
| `cnn` | 96.48% | 60.00% | 96.36% | 96.11% | 93.81% | 80.72% | 64.18% | 70.97% |
| `clip_linear` | 93.21% | 70.00% | 92.96% | 92.97% | 90.11% | 89.38% | 77.77% | 69.07% |
| `clip_knn` | 91.32% | 57.50% | 91.46% | 90.75% | 85.69% | 90.02% | 74.18% | 63.34% |

Full metrics (accuracy, precision, recall, F1, confusion matrix, ROC-AUC, sample count, inference time) are in `results/<method>__<dataset>.json`, with predictions in `results/<method>__<dataset>_preds.csv`. See [`report/claims_vs_results.md`](report/claims_vs_results.md) for the paper-claims comparison and [`report/person1_wang.md`](report/person1_wang.md) for the Wang et al. write-up and robustness discussion.

**General-photo detector (used by the demo for full-size photos).** The table above only covers 32×32 images, so we also trained our own detector for normal photos: a calibrated RBF SVM on frozen CLIP ViT-B/32 features. It was trained on about 10,300 full-size images: real photos (COCO 2017 and professional photos from Wikimedia Commons) and AI images (Stable Diffusion 1.4 / 2.1 / XL, DeepFloyd IF, Midjourney, DALL-E 3), plus 4,000 CIFAKE training images. It is not one of the four reproduced papers, so its scores are listed separately, each with the images it was measured on:

| Method | Held-out full-size photos | `cifake_test` (2,000-image balanced subset) | `extra_test` |
|---|---:|---:|---:|
| `general_clip` | 95.50% (2,179 images, ROC-AUC 0.992) | 92.85% | 79.50% (not a new generator for this model, see below) |

The held-out photos are de-duplicated: we removed 406 of the original 2,585 test photos that had a near-identical image in training (cosine similarity of their CLIP features 0.95 or more; mostly Midjourney and DALL-E 3 images that appear more than once in their source datasets). On all 2,585 the score was 96.09%, which overstates it. Accuracy on the clean held-out photos by source: everyday photos 97.8%, professional photos 96.0%, Midjourney 98.0%, DALL-E 3 97.8%, SDXL 97.2%, DeepFloyd IF 95.6%, SD 1.4 90.0%, SD 2.1 86.1%. A second training round with about 2,500 more professional photos and 2,600 more AI images raised accuracy on the same clean held-out photos from 93.3% to 95.5%, and cut missed AI images from 93 to 58. The model was trained on other Midjourney images, so its `extra_test` score does not measure an unseen generator. Its `cifake_test` score is on a 2,000-image subset, not the full 20,000, so it is not directly comparable to the main table, and it has not been run on the distorted sets yet. Code, data sources and commands: [`general/README.md`](general/README.md).

**Key findings:**
- **In-domain (CIFAKE):** the trained CNNs are best. `resnet50_noaug` reaches 97.31%, `resnet50_aug` 96.98% and the small `cnn` 96.48% (above the CIFAKE paper's ~93%). The CLIP linear probe reaches 93.21%, and the handcrafted LightGBM 90.35%.
- **New generator (`extra_test`, Midjourney at 32×32):** every 32×32 model drops a lot. The best are `handcrafted_svm` (71.00%) and `clip_linear` (70.00%). The ResNets and the CNN fall to 60–62%, mostly by missing the fakes (fake recall 23–26%).
- **Robustness:** blur/JPEG augmentation (`resnet50_aug`) keeps accuracy under Gaussian blur (92.94% at `σ=1.5`, vs 51.71% for `resnet50_noaug`). Every model without blur augmentation loses 10–46 points at `σ=1.5`. Under JPEG down to `Q=50`, every model stays within about 6 points of its clean accuracy.
- **Full-size photos:** the 32×32 models are not built for normal photos. The general-photo detector, trained on full-size images from six generators, reaches 95.50% on de-duplicated held-out photos.

## Repository Layout

```
.
├── AGENTS.md                 # project plan, conventions, and per-person briefs
├── README.md                 # this file
├── requirements.txt          # pinned Python dependencies
├── common/                   # shared data prep, split, evaluation, distortions, random baseline (Person 1)
├── splits/                   # committed CSVs: train/val/test, extra_test, distorted splits
├── wang_resnet/              # Wang-style ResNet-50 train/predict code and README (Person 1)
├── handcrafted/              # HOG + LBP + DCT features, LightGBM and linear SVM (Person 2)
├── cnn/                      # Small CNN on CIFAKE (Person 3)
├── clip/                     # CLIP features, linear probe and k-NN (Person 4)
├── gradcam/                  # Grad-CAM on the CIFAKE CNN (Person 5)
├── demo/                     # Gradio upload demo (Person 5)
├── general/                  # general-photo detector: CLIP features + SVM on full-size photos (Person 5)
├── results/                  # committed <method>__<dataset>.json and _preds.csv, summary.csv
├── figures/                  # committed figures for the report
├── report/                   # report sections and claims-vs-results table
├── data/                     # NOT committed (gitignored): cifake/, extra_test/, distorted/
└── models/                   # NOT committed (gitignored): model weights, shared via Drive
```

Labels and conventions are shared across all methods; do not create custom splits. Every method folder must contain a `predict.py` implementing the shared interface (see below) and a `README.md` with exact commands.

## Setup

```bash
pip install -r requirements.txt
```

Set `DATA_DIR` if your data lives outside `./data`:

```bash
# Linux / macOS / Colab
export DATA_DIR=/path/to/data

# PowerShell (Windows)
$env:DATA_DIR="C:\path\to\data"
```

## Data Preparation

```bash
# Download CIFAKE (via kagglehub) and create splits/train.csv, val.csv, test.csv
python common/prepare_cifake.py
# If data/cifake/ already exists:
python common/prepare_cifake.py --skip-download

# Build extra_test: 100 real (CIFAR-100 test) + 100 fake (Midjourney), 32x32 JPEG
python common/prepare_extra_test.py

# Build distorted test sets from splits/test.csv
python common/distortions.py

# Verify on-disk paths, extra_test format/hashes, and distorted MAD
python common/verify_data.py
```

Data facts:

- **CIFAKE** (`data/cifake/`): official train/test split; `splits/train.csv` = 90,000 images (45k REAL / 45k FAKE), `splits/val.csv` = 10,000 (5k / 5k) carved from the official train set (10%, stratified, seed 42), `splits/test.csv` = 20,000 (10k / 10k) = official CIFAKE test set. Images are 32×32 RGB.
- **Extra test set** (`splits/extra_test.csv`): 200 images (100 REAL from CIFAR-100, 100 FAKE from Midjourney via `ehristoforu/midjourney-images`), resized to 32×32 and saved as JPEG. The 100 FAKE files are only 50 distinct pictures: they form 50 near-identical pairs (the source dataset holds each picture twice), so the set has 150 distinct images. Sources/licenses are in `splits/extra_test_sources.csv`.
- **Distorted test sets** (`splits/jpeg_q{90,70,50}.csv`, `splits/blur_s{0.5,1.0,1.5}.csv`): 20,000 images each, generated from `splits/test.csv` by `common/distortions.py`.

All image paths in split CSVs are relative to `DATA_DIR`.

## Shared Predict Interface

Every method exposes `load_model`, `predict`, and `predict_batch` in `<folder>/predict.py`:

```python
from PIL import Image
import numpy as np

def load_model(path: str | None = None):
    """Load weights or a fitted classifier. Return an object used by the functions below."""

def predict(model, image: Image.Image) -> float:
    """Return probability that the image is FAKE, in [0, 1]."""

def predict_batch(model, images: list[Image.Image]) -> np.ndarray:
    """Return an array of shape (N,) with probabilities of FAKE."""
```

The evaluation script and demo call only these functions. Method names are `random`, `resnet50_noaug`, `resnet50_aug`, `handcrafted_lgbm`, `handcrafted_svm`, `cnn`, `clip_linear`, `clip_knn`; dataset names are `cifake_test`, `extra_test`, `jpeg_q90`, `jpeg_q70`, `jpeg_q50`, `blur_s0.5`, `blur_s1.0`, `blur_s1.5`.

## Evaluation

```bash
# Random baseline on the CIFAKE test split
python common/evaluate.py --method random --split splits/test.csv

# Example: evaluate a trained model (dataset name inferred from split for test.csv -> cifake_test)
python common/evaluate.py --method resnet50_aug --split splits/test.csv --model-path models/resnet50_aug.pt
python common/evaluate.py --method resnet50_aug --split splits/blur_s1.5.csv --model-path models/resnet50_aug.pt
python common/evaluate.py --method resnet50_aug --split splits/extra_test.csv --model-path models/resnet50_aug.pt

# Evaluate all available methods on all datasets and rebuild results/summary.csv
python common/run_all.py

# Regenerate figures/robustness_plot.png and figures/speed_vs_accuracy.png
python common/plot_results.py
```

Each evaluation writes:

- `results/<method>__<dataset>.json`: accuracy, precision, recall, F1, confusion matrix, ROC-AUC, sample count, inference time per image, and split path.
- `results/<method>__<dataset>_preds.csv`: columns `path,label,prob_fake`.

`common/evaluate.py` loads each `<folder>/predict.py` by file path (so a local `clip/` folder does not shadow an installed package) and supports `--predict-path <path>` for custom/dummy modules. See [`common/README.md`](common/README.md) for the full data/evaluation guide and the dummy `predict.py` template.

## Training Methods

### Wang-style ResNet-50 (`wang_resnet/`)

Pretrained ImageNet ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`), 1-logit head, `BCEWithLogitsLoss`, `AdamW(lr=1e-4, weight_decay=1e-4)`, seed 42, 64×64 input.

Weights are not committed; download `resnet50_noaug.pt` and `resnet50_aug.pt` into `models/` from the Google Drive folder linked in [`wang_resnet/README.md`](wang_resnet/README.md).

```bash
# Actual trained setting: 50,000 CIFAKE training images, 2 epochs, CPU
python wang_resnet/train.py --max-train-samples 50000 --epochs 2 --img-size 64 --batch-size 64
python wang_resnet/train.py --aug --max-train-samples 50000 --epochs 2 --img-size 64 --batch-size 64

# Quick local prototype (CPU-friendly)
python wang_resnet/train.py --max-train-samples 5000 --max-val-samples 1000 --epochs 1
```

`--aug` enables Wang et al.'s training augmentation: random Gaussian blur (`p=0.5`, `sigma ~ U[0.1, 2.0]`) and random JPEG compression (`p=0.5`, `quality ~ U[30, 100]`). Augmentation is applied during training only, never at validation/evaluation. Training uses `splits/train.csv` and tunes on `splits/val.csv` only; `splits/test.csv` and `splits/extra_test.csv` are never used for training or model selection. For Google Colab, see `wang_resnet/train_colab.ipynb`; full details are in [`wang_resnet/README.md`](wang_resnet/README.md).

The other method folders (`handcrafted/`, `cnn/`, `clip/`) each have a `README.md` with the exact train and evaluate commands. Person 5's folders: [`gradcam/README.md`](gradcam/README.md) (Grad-CAM), [`demo/README.md`](demo/README.md) (upload demo) and [`general/README.md`](general/README.md) (general-photo detector, with the Drive link for its weights).

## Honest Notes on Deviations

- **Wang et al. domain:** the paper trained on ProGAN/LSUN GAN images; we train on CIFAKE (Stable Diffusion v1.4 latent-diffusion fakes) and apply their blur/JPEG augmentation recipe.
- **Training subset:** `resnet50_noaug` and `resnet50_aug` were trained on 50,000 CIFAKE training images for 2 epochs on CPU (the `AGENTS.md` fallback when a full 100k run exceeds ~1 hour), not the full 90k train split.
- **Resolution:** CIFAKE images are 32×32, upscaled to 64×64 for ResNet-50 (vs. higher-resolution crops in Wang et al.).
- **Extra test set:** both real and fake images are 32×32 JPEG; both CIFAKE and Midjourney fakes start at higher resolution and are downscaled (CIFAKE's Stable Diffusion 1.4 images were rendered at 512 px and resized to 32 px with bilinear interpolation, paper Section 3.5), but the Midjourney ones come from a different generator and are saved as JPEG.
- **Dataset policy:** nothing is trained or tuned on `splits/test.csv`, `splits/extra_test.csv`, or the distorted sets.

## Report and Figures

- [`report/final_report.pdf`](report/final_report.pdf) — the final report (all methods, results, Grad-CAM, demo).

- [`report/person1_wang.md`](report/person1_wang.md) — Wang et al. review, data/split description, evaluation protocol, robustness/generalization results, deviations.
- [`report/person2_handcrafted.md`](report/person2_handcrafted.md) — handcrafted features: review, parameter study, speed vs. accuracy.
- [`report/person3_cifake_cnn.md`](report/person3_cifake_cnn.md) — CIFAKE CNN: architecture, training, accuracy reproduction.
- [`report/person4_ojha.md`](report/person4_ojha.md) — Ojha et al. (CLIP): method, generalization results, failure cases.
- [`report/claims_vs_results.md`](report/claims_vs_results.md) — paper claims vs. our results table.
- `figures/robustness_plot.png` — accuracy vs. JPEG quality and blur strength.
- `figures/speed_vs_accuracy.png` — inference time per image vs. `cifake_test` accuracy.
- `figures/gradcam_grid.png`, `figures/gradcam_errors.png`, `figures/gradcam_mean_maps.png` and `results/gradcam_stats.json` — Grad-CAM on the CIFAKE CNN, maps taken after BatchNorm and ReLU (see [`gradcam/README.md`](gradcam/README.md)). `results/gradcam_layer_check.json` compares this with our first, incorrect target layer.
