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

- **Architecture & training (`wang_resnet/train.py`):** ImageNet-pretrained ResNet-50 with a 1-logit linear head (`BCEWithLogitsLoss`), fine-tuned for 3 epochs at `64x64` resolution (`AdamW`, `lr=1e-4`, batch size `64`).
  - `resnet50_noaug`: resize + random horizontal flip + ImageNet normalization.
  - `resnet50_aug`: Wang et al. recipe adding random Gaussian blur (`p=0.5`, `sigma ~ U[0.1, 2.0]`) and random JPEG compression (`p=0.5`, `quality ~ U[30, 100]`) before resizing.
- **Key deviations (honest notes):**
  1. **Training data:** Wang et al. trained on ProGAN/LSUN images (GANs); we train on CIFAKE (Stable Diffusion v1.4, a latent diffusion model).
  2. **Resolution:** CIFAKE images are `32x32`, upscaled internally to `64x64` for ResNet-50 (vs. `224x224` crops of higher-resolution images in Wang et al.).
  3. **Extra test set:** `extra_test` images are resized to `32x32` to match CIFAKE's resolution.

## 5. Robustness and Generalization Results

*Pending GPU training of `resnet50_noaug` and `resnet50_aug` via `wang_resnet/train_colab.ipynb` and running `python common/run_all.py`. Numbers will be populated strictly from `results/*.json` and `results/summary.csv`.*
