# Person 3 Report Section: Small CNN on CIFAKE (Bird & Lotfi, 2024)

## 1. Review of the Paper (`cifake`)

**Paper:** Jordan J. Bird and Ahmad Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*, IEEE Access, 2024 (`arXiv:2303.14126`).

**Problem & Dataset:** The paper introduces **CIFAKE**, which reportedly contains 120,000 balanced `32x32` RGB images spanning the 10 CIFAR-10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). Half of the images are real CIFAR-10 photographs (`label = 0`), and the other half are reported as synthetic images generated with a latent diffusion model (`label = 1`).

**Method & Main Claim:** Bird & Lotfi train standard Convolutional Neural Networks (CNNs) described as using `Conv2D`, `MaxPooling2D`, `Flatten`, and `Dense` layers to classify real vs. AI-generated images. After tuning across a reported 36 network topologies, the paper reports a peak CNN accuracy of about **92.98%** (summarized as ~93% in `AGENTS.md`) on the CIFAKE test set. The paper also reports using Grad-CAM to highlight which regions of the image drive predictions (covered by Person 5 in `report/person5_cifake_explainability.md`).

> **Note:** We did not reproduce the full 36-topology grid search; exact filter counts, optimizer defaults, and epoch budget for the winning topology should be verified directly against the published PDF if needed for the final report.

---

## 2. Our Implementation

We implemented a compact PyTorch CNN called `CifakeCNN` in [`cnn/model.py`](../cnn/model.py) designed specifically for `32x32` RGB images.

### Architecture

- **Input:** `32x32x3` RGB image, scaled to `[-1, 1]` using mean `0.5` and std `0.5`.
- **Block 1:** `Conv2d(3, 32, 3x3, padding=1)` -> `BatchNorm2d(32)` -> `ReLU` -> `MaxPool2d(2x2)` (`32x32` -> `16x16`).
- **Block 2:** `Conv2d(32, 64, 3x3, padding=1)` -> `BatchNorm2d(64)` -> `ReLU` -> `MaxPool2d(2x2)` (`16x16` -> `8x8`).
- **Block 3:** `Conv2d(64, 128, 3x3, padding=1)` -> `BatchNorm2d(128)` -> `ReLU` -> `MaxPool2d(2x2)` (`8x8` -> `4x4`).
- **Classifier head:** `Flatten` -> `Linear(2048, 256)` -> `ReLU` -> `Dropout(0.5)` -> `Linear(256, 1)`.
- **Output:** one logit, converted to `prob_fake = sigmoid(logit)` in `[0, 1]`. Classification threshold is `0.5`.
- **Size:** **618,497 trainable parameters**; saved checkpoint `models/cnn.pt` is **2.37 MB**.
- **Grad-CAM target layer:** `model.conv3` (accessible via `model.get_target_layer()`), outputting `128x8x8` feature maps before the final pooling layer.

### Training Setup (`cnn/train.py`)

We strictly followed the shared splits created by Person 1:
- **Train:** `splits/train.csv` — 90,000 images (45,000 REAL, 45,000 FAKE).
- **Validation:** `splits/val.csv` — 10,000 images (5,000 REAL, 5,000 FAKE).
- **Test / Extra test:** `splits/test.csv` and `splits/extra_test.csv` were **never** used for training or model selection.

Hyperparameters:
- Loss: `BCEWithLogitsLoss`
- Optimizer: `Adam(lr=1e-3, weight_decay=1e-4)`
- LR schedule: `CosineAnnealingLR` over 12 epochs
- Batch size: `128`
- Augmentation: random horizontal flip (`p = 0.5`) during training only
- Seed: `42` (Python, NumPy, PyTorch)
- Hardware: CPU (`torch 2.11.0+cpu`), images preloaded into RAM (`--preload`) to avoid repeated NTFS disk reads.

Before full training, we ran a 5,000-image prototype (1,000 val, 3 epochs) which reached **88.60%** validation accuracy in **12.8 seconds** of training (~4.2 s/epoch) `[no source file]`. This confirmed the pipeline was fast enough to train on the **full 90,000-image training split** well under the 1-hour guideline.

---

## 3. Training Curves

Full 12-epoch training on all 90,000 images took **1,006.2 seconds (~16.8 minutes)** of training time (excluding the one-time RAM preload). The best checkpoint by validation accuracy was saved at **epoch 12** with **96.58%** validation accuracy (`val_loss = 0.0914`, `train_acc = 97.62%`).

![CifakeCNN training loss and accuracy curves](../figures/cnn_training.png)

Key observations from `results/cnn_training_history.json`:
- Validation accuracy crossed the paper's reported ~92.98% mark by **epoch 3** (93.69%).
- Transient validation spikes occurred at epoch 2 (90.19%) and epoch 8 (93.08%) while the learning rate was still relatively high, before smoothing out as the cosine schedule decayed the learning rate below `2e-4` (epochs 9–12: 96.24% -> 96.27% -> 96.46% -> 96.58%).

---

## 4. Evaluation Results

All evaluations used `common/evaluate.py` with `cnn/predict.py` (shared `load_model`, `predict`, `predict_batch` interface) and threshold `0.5`. Every number below comes directly from `results/cnn__<dataset>.json`.

| Dataset | Samples | Accuracy | Precision | Recall | F1 | ROC-AUC | Inf. Time (ms/img) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cifake_test` | 20,000 | **96.48%** | 96.51% | 96.45% | 96.48% | **0.9950** | **0.259** | `[[9651, 349], [355, 9645]]` |
| `extra_test` | 200 | **60.00%** | 83.33% | 25.00% | 38.46% | **0.8323** | 0.371 | `[[95, 5], [75, 25]]` |
| `jpeg_q90` | 20,000 | 96.36% | 96.56% | 96.14% | 96.35% | 0.9945 | 0.341 | `[[9657, 343], [386, 9614]]` |
| `jpeg_q70` | 20,000 | 96.11% | 94.51% | 97.92% | 96.18% | 0.9945 | 0.316 | `[[9431, 569], [208, 9792]]` |
| `jpeg_q50` | 20,000 | 93.81% | 90.67% | 97.66% | 94.03% | 0.9888 | 0.290 | `[[8995, 1005], [234, 9766]]` |
| `blur_s0.5` | 20,000 | 80.72% | 99.58% | 61.69% | 76.18% | 0.9777 | 0.299 | `[[9974, 26], [3831, 6169]]` |
| `blur_s1.0` | 20,000 | 64.18% | 96.19% | 29.52% | 45.18% | 0.8156 | 0.339 | `[[9883, 117], [7048, 2952]]` |
| `blur_s1.5` | 20,000 | 70.97% | 83.98% | 51.83% | 64.10% | 0.8082 | 0.340 | `[[9011, 989], [4817, 5183]]` |

### Confusion Matrices: In-Domain vs. Cross-Generator

![Confusion matrices for CifakeCNN on cifake_test and extra_test](../figures/cnn_confusion_matrix.png)

On `cifake_test`, errors are almost perfectly symmetric (349 false positives vs. 355 false negatives). On `extra_test` (100 CIFAR-100 real images + 100 Midjourney fakes downscaled to `32x32`), the CNN keeps **95/100** real images correct, but misses **75/100** Midjourney fakes at the `0.5` threshold (25% recall). Interestingly, its **ROC-AUC is still 0.8323** — meaning the model's score *ranking* still separates many Midjourney fakes above real images, even though the fixed `0.5` probability threshold is poorly calibrated for a new generator.

### Distortion Robustness vs. ResNet-50 Baselines

![Distortion robustness comparing CifakeCNN with ResNet-50 baselines](../figures/cnn_robustness.png)

- **JPEG compression:** `CifakeCNN` is naturally robust down to `Q=50`, losing only 2.67 percentage points (`96.48%` -> `93.81%`). As JPEG quality drops, false positives increase more than false negatives (precision drops to 90.67%, recall rises to 97.66%), suggesting JPEG compression introduces high-frequency artifacts the CNN partly associates with AI images.
- **Gaussian blur:** Like `resnet50_noaug`, `CifakeCNN` was trained without blur augmentation and degrades sharply under blur (`80.72%` at `sigma=0.5`, `64.18%` at `sigma=1.0`, `70.97%` at `sigma=1.5`), compared to `resnet50_aug` which stays at `92.94%` at `sigma=1.5`. The slight accuracy uptick from `sigma=1.0` to `sigma=1.5` occurs even as ROC-AUC decreases (`0.8156` -> `0.8082`), indicating that heavier blur shifts predictions closer to the decision boundary rather than improving discrimination.

---

## 5. Paper Claim vs. Our Result

| Claim (`cifake`, Bird & Lotfi 2024) | Our Result | Verdict | Reason |
|---|---|---|---|
| A CNN classifies real vs. latent-diffusion fakes on CIFAKE at about 93% accuracy (the paper reports ~92.98%). | **96.48%** accuracy (**0.9950** ROC-AUC) on `cifake_test` (`n = 20,000`), at **0.259 ms/image** CPU inference. | **Reproduced** | Our compact 3-block CNN exceeds the reported ~92.98% figure by +3.50 percentage points on the same official test set. |

---

## 6. Differences from the Paper & Obstacles

- **Why our accuracy is higher (96.48% vs. 92.98%):** Our `CifakeCNN` adds `BatchNorm2d` after each convolution, `Dropout(0.5)` in the classifier head, random horizontal flip augmentation, and cosine learning-rate decay in PyTorch. Any one of these regularizers improves generalization and optimization stability on `32x32` images.
- **Optional MobileNet skipped:** The Day 3 brief lists fine-tuning MobileNet as *optional*. Because this environment is CPU-only (`torch 2.11.0+cpu`), we prioritized delivering a complete, well-validated full 90k `CifakeCNN` run evaluated across all 8 datasets instead of adding a slow optional model.
- **Windows disk I/O during data loading:** Reading 90,000 small JPEGs from NTFS ran at roughly 110–135 images/s `[no source file]`. Using `--preload` cached the dataset into a compact `uint8` RAM array (`90000 x 32 x 32 x 3` bytes = ~276.48 MB decimal / 263.67 MiB), making each training epoch take 71.42–98.99 seconds on CPU.
- **Cross-generator generalization:** High in-domain accuracy on CIFAKE does not guarantee strong detection on unseen generators like Midjourney (`60.00%` accuracy at threshold `0.5`, despite `0.8323` ROC-AUC). Note that `extra_test` fakes were downscaled from higher resolution to `32x32` JPEG, which is itself a domain shift relative to natively `32x32` CIFAKE images.
- **Local dataset regeneration:** `data/` was not present locally, so we downloaded CIFAKE via `kagglehub` and regenerated `data/extra_test/` and `data/distorted/` locally using Person 1's scripts with `--splits-dir` pointed at a temporary scratch folder so the committed `splits/*.csv` files were never modified. Our `extra_test` result depends on that regenerated set being identical to the team's (see `report/person3_handoff.md` for details).

---

## 7. Exact Commands to Reproduce

```bash
# Train 5k prototype
python cnn/train.py --max-train-samples 5000 --max-val-samples 1000 --epochs 3 --batch-size 128 --preload --save-path models/cnn_proto.pt --history-path results/cnn_proto_history.json

# Full 90k training
python cnn/train.py --epochs 12 --batch-size 128 --lr 0.001 --preload --save-path models/cnn.pt --history-path results/cnn_training_history.json

# Evaluate on all 8 datasets
python common/evaluate.py --method cnn --split splits/test.csv --model-path models/cnn.pt --batch-size 128
python common/evaluate.py --method cnn --split splits/extra_test.csv --model-path models/cnn.pt --batch-size 128
python common/evaluate.py --method cnn --split splits/jpeg_q90.csv --model-path models/cnn.pt --batch-size 128
python common/evaluate.py --method cnn --split splits/jpeg_q70.csv --model-path models/cnn.pt --batch-size 128
python common/evaluate.py --method cnn --split splits/jpeg_q50.csv --model-path models/cnn.pt --batch-size 128
python common/evaluate.py --method cnn --split splits/blur_s0.5.csv --model-path models/cnn.pt --batch-size 128
python common/evaluate.py --method cnn --split splits/blur_s1.0.csv --model-path models/cnn.pt --batch-size 128
python common/evaluate.py --method cnn --split splits/blur_s1.5.csv --model-path models/cnn.pt --batch-size 128

# Generate figures
python cnn/plot_figures.py
```

