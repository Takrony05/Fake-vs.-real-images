# Person 1 Report: Data, Evaluation Protocol, and Wang et al. ResNet-50

## 1. Review of Wang et al. (CVPR 2020)

- **Paper:** Wang et al., *CNN-generated images are surprisingly easy to spot... for now* (CVPR 2020, https://arxiv.org/abs/1912.11035).
- **Core idea:** A standard image classifier (ResNet-50 pretrained on ImageNet) trained on real vs. fake images from a single GAN generator (ProGAN on LSUN) can generalize to unseen generators **if** trained with aggressive post-processing augmentations—specifically random Gaussian blur and random JPEG compression (each applied with probability ~0.5 during training).
- **Why augmentations help:** Without blur/JPEG augmentation, a CNN can overfit to fragile high-frequency artifacts or compression cues specific to the training generator. Adding blur and JPEG forces the classifier to rely on more robust spatial/structural cues that transfer better across generators and survive real-world image degradation.

## 2. Dataset, Splits, and Extra Test Set

- **Primary dataset:** CIFAKE (Bird & Lotfi, IEEE Access 2024), consisting of 32x32 RGB images (`0 = REAL`, `1 = FAKE`).
  - `splits/train.csv`: 90,000 images (45,000 REAL, 45,000 FAKE) — 90% stratified split of the official CIFAKE train set (seed `42`).
  - `splits/val.csv`: 10,000 images (5,000 REAL, 5,000 FAKE) — 10% stratified split of the official CIFAKE train set (seed `42`).
  - `splits/test.csv` (`cifake_test`): 20,000 images (10,000 REAL, 10,000 FAKE) — official CIFAKE test set.
- **Extra test set (`splits/extra_test.csv`):** 200 images resized to 32x32 and saved as JPEG (`quality=95`) to match CIFAKE's `.jpg` format (avoiding PNG-vs-JPEG compression shortcuts):
  - 100 real photos sampled from `CIFAR100` test set (seed `42`, disjoint from CIFAR-10 used in CIFAKE).
  - 100 AI-generated images from Midjourney (`ehristoforu/midjourney-images`, a non-CIFAKE generator), downscaled to 32x32.
  - Per-image sources and licenses are recorded in `splits/extra_test_sources.csv`. Note: Midjourney images are downscaled from higher-resolution originals, whereas CIFAKE fakes were generated directly at 32x32.
- **Distorted test sets:** Generated from `cifake_test` using `common/distortions.py`:
  - JPEG compression: `jpeg_q90`, `jpeg_q70`, `jpeg_q50`.
  - Gaussian blur: `blur_s0.5`, `blur_s1.0`, `blur_s1.5`.

## 3. Shared Evaluation Protocol

All methods implement `load_model`, `predict`, and `predict_batch` in `<folder>/predict.py` and are evaluated by `common/evaluate.py` using the same splits, threshold `0.5` on `prob_fake`, and seed `42`. For each `(method, dataset)` pair, `evaluate.py` records accuracy, precision, recall, F1, ROC-AUC, confusion matrix, sample count, and per-image inference time in `results/<method>__<dataset>.json` and per-image predictions in `results/<method>__<dataset>_preds.csv`.

## 4. Implementation and Deviations from Wang et al.

- **Architecture & training (`wang_resnet/train.py`):** ImageNet-pretrained ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`) with a 1-logit linear head (`BCEWithLogitsLoss`), fine-tuned for **2 epochs** at `64x64` resolution (`AdamW`, `lr=1e-4`, `weight_decay=1e-4`, batch size `64`, seed `42`) on **50,000** training images sampled from `splits/train.csv` (using the `AGENTS.md` 50k policy because 100k CPU training exceeds 1 hour; `resnet50_noaug` took 25m39s with `val_acc=0.9748`, `resnet50_aug` took 39m52s with `val_acc=0.9714`).
  - `resnet50_noaug`: resize + random horizontal flip + ImageNet normalization.
  - `resnet50_aug`: Wang et al. recipe adding random Gaussian blur (`p=0.5`, `sigma ~ U[0.1, 2.0]`) and random JPEG compression (`p=0.5`, `quality ~ U[30, 100]`) before resizing.
- **Key deviations (honest notes):**
  1. **Training data:** Wang et al. trained on ProGAN/LSUN images (GANs); we train on CIFAKE (Stable Diffusion v1.4, a latent diffusion model).
  2. **Training subset & epochs:** Trained on 50,000 images for 2 epochs on CPU (following the `AGENTS.md` 50k fallback when 100k takes >1 hour).
  3. **Resolution:** CIFAKE images are `32x32`, upscaled internally to `64x64` for ResNet-50 (vs. `224x224` crops of higher-resolution images in Wang et al.).
  4. **Extra test set:** `extra_test` images are resized to `32x32` to match CIFAKE's resolution.

## 5. Robustness and Generalization Results

Measured accuracy from `results/summary.csv` and `results/*.json`:

| Method | `cifake_test` | `extra_test` | `jpeg_q90` | `jpeg_q70` | `jpeg_q50` | `blur_s0.5` | `blur_s1.0` | `blur_s1.5` | CPU ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 49.54% | 51.00% | 49.54% | 49.54% | 49.54% | 49.54% | 49.54% | 49.54% | 0.0006 |
| `resnet50_noaug` | **97.32%** | **62.00%** | **97.02%** | **97.46%** | **95.58%** | 83.14% | 52.55% | 51.71% | 4.65 |
| `resnet50_aug` | 96.98% | 60.00% | 96.72% | 96.91% | 95.26% | **94.51%** | **94.42%** | **92.94%** | 4.33 |

Additional metrics on `cifake_test` and `extra_test`:
- `resnet50_noaug`: `cifake_test` ROC-AUC `0.9972` (F1 `0.9728`), `extra_test` ROC-AUC `0.8083` (recall `26.0%`, precision `92.86%`).
- `resnet50_aug`: `cifake_test` ROC-AUC `0.9964` (F1 `0.9694`), `extra_test` ROC-AUC `0.7902` (recall `23.0%`, precision `88.46%`).

**Key findings:**
1. **Distortion robustness:** Blur/JPEG augmentation (`resnet50_aug`) preserves high accuracy under Gaussian blur (`92.94%` at `σ=1.5`), whereas `resnet50_noaug` collapses to near-chance (`51.71%` at `σ=1.5`). Both stay above `95%` under JPEG compression down to `Q=50`.
2. **Cross-generator generalization (`extra_test`):** Both models drop to `60–62%` accuracy (low fake recall `23–26%`) on Midjourney images resized to 32x32, showing that Wang's blur/JPEG augmentation alone did not bridge the gap from Stable Diffusion v1.4 to Midjourney at 32x32.
