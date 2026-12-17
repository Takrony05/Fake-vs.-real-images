# Paper Claims vs. Our Results

All numbers in this table come strictly from `results/summary.csv` and `results/<method>__<dataset>.json`. Any method not yet trained/evaluated is marked **Pending**.

| Paper / Method | Published Claim | Our Measured Result | Verdict | One-Line Reason |
|---|---|---|---|---|
| `random` (Baseline) | ~50.0% accuracy on balanced data | `cifake_test`: 49.54%, `extra_test`: 51.00%, `jpeg_q{90,70,50}`: 49.54% / 49.80% / 50.31%, `blur_s{0.5,1.0,1.5}`: 49.63% / 49.81% / 50.18% | Reproduced | Uniform random predictions yield ~50% accuracy across all balanced datasets. |
| `cifake` — Bird & Lotfi (IEEE Access 2024) (`cnn`) | CNN classifies real vs. latent-diffusion fakes at ~93% accuracy; Grad-CAM explains decisions | **Pending** (Person 3 & Person 5) | Pending | Awaiting `cnn/predict.py` and `models/cnn.pt`. |
| `wang` — Wang et al. (CVPR 2020) (`resnet50_noaug`, `resnet50_aug`) | ResNet-50 with blur/JPEG augmentation generalizes to unseen generators and resists distortions | **Pending** (Colab GPU run via `wang_resnet/train_colab.ipynb`) | Pending | Code ready; awaiting GPU training on Colab (local machine is CPU-only). |
| `ojha` — Ojha et al. (CVPR 2023) (`clip_linear`, `clip_knn`) | Linear probe / k-NN on frozen CLIP features generalizes better to unseen generators than a trained classifier | **Pending** (Person 4) | Pending | Awaiting `clip/predict.py` and trained probes. |
| `handcrafted` (2026) (`handcrafted_lgbm`, `handcrafted_svm`) | Handcrafted features (HOG, LBP, DCT) with boosted/linear classifiers are competitive and fast | **Pending** (Person 2) | Pending | Awaiting `handcrafted/predict.py` and trained models. |

## Notes on Deviations
- **Wang et al. training domain:** Trained on CIFAKE (32x32 latent diffusion, upscaled to 64x64) rather than ProGAN/LSUN.
- **Extra test set resolution:** Resized to 32x32 to match CIFAKE.
- **Subsets:** If any method uses 50k training images instead of 90k due to compute limits, it will be noted here once reported.
