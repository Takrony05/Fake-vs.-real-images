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
| `handcrafted_lgbm` | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `handcrafted_svm` | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `cnn` | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `clip_linear` | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `clip_knn` | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |

Full metrics (accuracy, precision, recall, F1, confusion matrix, ROC-AUC, sample count, inference time) are in `results/<method>__<dataset>.json`, with predictions in `results/<method>__<dataset>_preds.csv`. See [`report/claims_vs_results.md`](report/claims_vs_results.md) for the paper-claims comparison and [`report/person1_wang.md`](report/person1_wang.md) for the Wang et al. write-up and robustness discussion.

**Key findings so far (Wang-style ResNet-50):** blur/JPEG augmentation (`resnet50_aug`) preserves accuracy under Gaussian blur (`92.94%` at `σ=1.5` vs `51.71%` for `resnet50_noaug`), while both models stay above `95%` on JPEG down to `Q=50`. Both drop to `60–62%` on `extra_test` (Midjourney downscaled to 32×32) with low fake recall (`23–26%`), so the augmentation did not fully generalize across generators at this resolution.

## Repository Layout

```
.
├── AGENTS.md                 # project plan, conventions, and per-person briefs
├── README.md                 # this file
├── requirements.txt          # pinned Python dependencies
├── common/                   # shared data prep, split, evaluation, distortions, random baseline (Person 1)
├── splits/                   # committed CSVs: train/val/test, extra_test, distorted splits
├── wang_resnet/              # Wang-style ResNet-50 train/predict code and README (Person 1)
├── handcrafted/              # HOG + LBP + DCT features, LightGBM and linear SVM (Person 2, pending)
├── cnn/                      # Small CNN on CIFAKE (Person 3, pending)
├── clip/                     # CLIP features, linear probe and k-NN (Person 4, pending)
├── gradcam/                  # Grad-CAM visualisations (Person 5, pending)
├── demo/                     # Gradio/Streamlit upload demo (Person 5, pending)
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
- **Extra test set** (`splits/extra_test.csv`): 200 images (100 REAL from CIFAR-100, 100 FAKE from Midjourney via `ehristoforu/midjourney-images`), resized to 32×32 and saved as JPEG. Sources/licenses are in `splits/extra_test_sources.csv`.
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

Other method folders (`handcrafted/`, `cnn/`, `clip/`, `gradcam/`, `demo/`) will be added to `main` as their owners deliver them; each folder has a `README.md` with exact train/evaluate commands.

## Honest Notes on Deviations

- **Wang et al. domain:** the paper trained on ProGAN/LSUN GAN images; we train on CIFAKE (Stable Diffusion v1.4 latent-diffusion fakes) and apply their blur/JPEG augmentation recipe.
- **Training subset:** `resnet50_noaug` and `resnet50_aug` were trained on 50,000 CIFAKE training images for 2 epochs on CPU (the `AGENTS.md` fallback when a full 100k run exceeds ~1 hour), not the full 90k train split.
- **Resolution:** CIFAKE images are 32×32, upscaled to 64×64 for ResNet-50 (vs. higher-resolution crops in Wang et al.).
- **Extra test set:** both real and fake images are 32×32 JPEG; the Midjourney fakes are downscaled from higher-resolution originals whereas CIFAKE fakes were generated natively at 32×32.
- **Dataset policy:** nothing is trained or tuned on `splits/test.csv`, `splits/extra_test.csv`, or the distorted sets.

## Report and Figures

- [`report/person1_wang.md`](report/person1_wang.md) — Wang et al. review, data/split description, evaluation protocol, robustness/generalization results, deviations.
- [`report/claims_vs_results.md`](report/claims_vs_results.md) — paper claims vs. our results table (other methods marked Pending).
- `figures/robustness_plot.png` — accuracy vs. JPEG quality and blur strength.
- `figures/speed_vs_accuracy.png` — inference time per image vs. `cifake_test` accuracy.
- Remaining report sections, poster, slides, and demo will be added by Persons 2–5.
