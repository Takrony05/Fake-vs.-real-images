# Paper Claims vs. Our Results

All numbers in this table come strictly from `results/summary.csv` and `results/<method>__<dataset>.json`. Any method not yet trained/evaluated is marked **Pending**.

| Paper / Method | Published Claim | Our Measured Result | Verdict | One-Line Reason |
|---|---|---|---|---|
| `random` (Baseline) | ~50.0% accuracy on balanced data | `cifake_test` & all 20k distorted sets: 49.54% (fresh seed 42 per dataset), `extra_test`: 51.00% | Reproduced | Uniform random predictions yield ~50% accuracy across all balanced datasets. |
| `cifake` — Bird & Lotfi (IEEE Access 2024) (`cnn`) | CNN classifies real vs. latent-diffusion fakes at ~93% accuracy; Grad-CAM explains decisions | **Pending** (Person 3 & Person 5) | Pending | Awaiting `cnn/predict.py` and `models/cnn.pt`. |
| `wang` — Wang et al. (CVPR 2020) (`resnet50_noaug`, `resnet50_aug`) | ResNet-50 with blur/JPEG augmentation generalizes to unseen generators and resists distortions | `cifake_test`: 97.32% (`noaug`) / 96.98% (`aug`); `blur_s1.5`: 51.71% (`noaug`) vs **92.94%** (`aug`); `extra_test`: 62.00% (`noaug`) / 60.00% (`aug`) | Partly reproduced | Blur/JPEG augmentation strongly preserves blur robustness (+41.2 pp at `σ=1.5`), but does not generalize from CIFAKE (SDv1.4) to 32x32 Midjourney (`extra_test`). |
| `ojha` — Ojha et al. (CVPR 2023) (`clip_linear`, `clip_knn`) | Linear probe / k-NN on frozen CLIP features generalizes better to unseen generators than a trained classifier | `cifake_test`: 93.21% (`clip_linear`, C=10) / 91.32% (`clip_knn`, k=9); `extra_test`: **70.00%** linear / 57.50% kNN vs 62.00% (`noaug`) / 60.00% (`aug`) ResNets; `extra_test` REAL/FAKE acc: linear 93/47%, kNN 89/26%, ResNets 98/26% and 97/23%; `blur_s1.5`: 69.08% linear / 63.34% kNN vs 92.94% `aug` | Partly reproduced | Linear probe beats both trained ResNets on `extra_test` (+8–10 pp) and roughly doubles fake recall (47% vs 23–26%), but kNN (k=9) is below them (57.5%); strong blur hurts CLIP probes more than the blur-augmented ResNet. Run with ViT-B-32 on a 4 GB GTX 1650. |
| `handcrafted` (2026) (`handcrafted_lgbm`, `handcrafted_svm`) | Handcrafted features (HOG, LBP, DCT) with boosted/linear classifiers are competitive and fast | **Pending** (Person 2) | Pending | Awaiting `handcrafted/predict.py` and trained models. |

## Notes on Deviations
- **Wang et al. training domain:** Trained on CIFAKE (32x32 latent diffusion, upscaled to 64x64) rather than ProGAN/LSUN.
- **Extra test set resolution:** Resized to 32x32 to match CIFAKE.
- **Subsets:** `resnet50_noaug` and `resnet50_aug` were trained on 50,000 images for 2 epochs on CPU (per `AGENTS.md` §5 50k policy when 100k exceeds 1 hour). Any other method using 50k subsets will be noted here once reported.
- **CLIP run (`ojha`):** executed locally with **ViT-B-32** (512-d, fp32) instead of the paper's ViT-L-14 due to the 4 GB GTX 1650 (ViT-L-14 measured 8.7 img/s vs 147 img/s for ViT-B-32); trained on the full 90,000-image `splits/train.csv`; linear `C=10` and kNN `k=9` chosen on `splits/val.csv` only; no blur/JPEG augmentation for the probe; `extra_test` is 32x32 Midjourney (diffusion) fakes vs CIFAR-100 real, i.e. diffusion-to-diffusion.
