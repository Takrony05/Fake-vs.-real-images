# Person 2 Report: Handcrafted Features (HOG + LBP + DCT) with LightGBM and a Linear SVM

*Draft. Every number below comes from a file in `results/` (named next to each table).*

## 1. Review of the paper

**Paper:** S. M. H. Nirob, M. Rahman, S. Ehsan, S. Haque, *Handcrafted Feature Fusion for Reliable Detection of AI-Generated Images*, arXiv:2601.19262, January 2026.

**Question.** Can classic, hand-designed image features, with no deep network, separate real photos from AI-generated ones on CIFAKE?

**Method.** The authors compute several feature families on each 32x32 CIFAKE image:
- raw pixels
- colour histograms
- DCT coefficients
- HOG
- LBP
- GLCM texture statistics
- wavelet energies

They group these into a "baseline" set (raw + histogram + DCT), an "advanced" set (HOG + LBP + GLCM + wavelet), and a "mixed" set (all of them). They train seven classifiers on each set: logistic regression, random forest, extra trees, HistGradientBoosting, XGBoost, LightGBM and CatBoost, plus soft voting and stacking. They use 50,000 CIFAKE images for training (10% held out for validation) and 10,000 for testing. The decision threshold is tuned on validation to maximise F1.

**Claim.** The paper's headline result is LightGBM on the mixed feature set, with PR-AUC 0.9879, ROC-AUC 0.9878, F1 0.9447 and Brier score 0.0414 (their Table III). Mixed features beat baseline or advanced features alone. In short, cheap handcrafted features with boosted trees are competitive. The paper reports balanced accuracy rather than plain accuracy.

**What we test.** Following our project plan, we keep three of the feature families (HOG, LBP, DCT) and two classifiers: LightGBM, the paper's best, and a linear SVM, which our brief requires and the paper does not use. We then check how well these features hold up under JPEG compression and blur, and on images from a different generator, using the shared evaluation code.

## 2. Features

All features are computed at CIFAKE's native 32x32 resolution with no resizing. The settings follow Section IV-B of the paper. Code: `handcrafted/hc_features.py`.

| Feature | What it captures | Our setting | Length |
|---|---|---|---|
| **HOG** (Histogram of Oriented Gradients) | Local edge directions: how strongly and in which direction brightness changes in each small cell | Grayscale, 9 orientation bins, 8x8-pixel cells, 2x2-cell blocks, L2-Hys normalisation. A 32x32 image has 3x3 block positions, each with 4 cells x 9 bins | 324 |
| **LBP** (Local Binary Patterns) | Fine texture: each pixel is compared with its 8 neighbours and the pattern is coded as a number | "Uniform" LBP, P = 8 neighbours, radius R = 1, normalised histogram of the 10 possible codes | 10 |
| **DCT** (Discrete Cosine Transform) | Frequency content: how much smooth (low-frequency) vs. detailed (high-frequency) variation the image has | 2D orthonormal DCT-II per RGB channel; keep the top-left 8x8 block of coefficients (the lowest frequencies) | 3 x 64 = 192 |
| **Total** | | Concatenated [HOG, LBP, DCT] | **526** |

**Sanity checks** (`handcrafted/prototype.py` and a separate correctness check):
- HOG length matches the formula.
- LBP codes are in 0-9 and the histogram equals a manual count.
- The DCT's first coefficient equals 32 x the channel mean, and the full DCT preserves image energy.
- No NaN values appear, and repeated or multi-process extraction gives identical vectors.

**Feature extraction.** We extracted features once for the full train (90,000) and val (10,000) splits using 12 processes. The main 526-value features took 50.74 s for train and 9.45 s for val (the extra 4x4-cell HOG block for the parameter study took another 52.30 s and 10.05 s; `results/handcrafted_extraction_timing.json`). The features are cached in `models/handcrafted_features_*.npy`. Test images are never cached: they only pass through `predict.py` during evaluation.

## 3. Classifiers and training

Code: `handcrafted/train.py`. The log is in `results/handcrafted_training.json`.

- **LightGBM** (gradient-boosted decision trees): learning rate 0.05, as in the paper; up to 1,000 trees with early stopping on the val split; `num_leaves` chosen from {31, 63, 127} by val accuracy; seed 42.
- **Linear SVM:** features standardised (zero mean, unit variance), then `LinearSVC` with no kernel. A kernel SVM is too slow for 90k samples. `C` is chosen from {0.001, 0.01, 0.1, 1} by val accuracy. An SVM outputs a score, not a probability, so we turn it into P(FAKE) with sigmoid (Platt) calibration fitted by 3-fold cross-validation on the train split.

Both final models are fitted on the train split only. Only the val split is used for choosing hyperparameters. The label threshold is the project-wide 0.5.

| Model | Chosen setting | Val accuracy | Val ROC-AUC | Fit time of final model | Total tuning time |
|---|---|---|---|---|---|
| `handcrafted_lgbm` | 127 leaves, 808 trees (early stopped) | 90.88% | 0.9701 | 226 s | 469 s |
| `handcrafted_svm` | C = 0.1 | 81.55% | 0.8938 | 53 s | 210 s |

Training ran on a 12-core laptop CPU, no GPU. With 31 and 63 leaves, LightGBM used all 1,000 trees without stopping early, so those two settings might improve slightly with more trees. The SVM was insensitive to `C`: all four values were within 0.2 points.

## 4. Results on all test sets

Source: `results/handcrafted_{lgbm,svm}__<dataset>.json`. These were produced with the shared `common/evaluate.py`. Each set has 20,000 images (10k real / 10k fake), except `extra_test`, which has 200 (100 / 100).

**Accuracy**

| Method | cifake_test | extra_test | jpeg_q90 | jpeg_q70 | jpeg_q50 | blur_s0.5 | blur_s1.0 | blur_s1.5 |
|---|---|---|---|---|---|---|---|---|
| `handcrafted_lgbm` | 90.35% | 54.50% | 90.21% | 90.30% | 89.32% | 87.86% | 84.91% | 80.32% |
| `handcrafted_svm` | 81.19% | 71.00% | 81.31% | 81.44% | 80.52% | 79.61% | 76.31% | 64.37% |

**Clean CIFAKE test set, more metrics**

| Method | Precision | Recall (fake) | F1 | ROC-AUC | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| `handcrafted_lgbm` | 0.9060 | 0.9005 | 0.9033 | 0.9686 | [[9066, 934], [995, 9005]] |
| `handcrafted_svm` | 0.8166 | 0.8046 | 0.8106 | 0.8953 | [[8193, 1807], [1954, 8046]] |

**Observations**

1. **LightGBM is clearly better than the linear SVM on CIFAKE** (90.35% vs. 81.19%). Boosted trees can combine features non-linearly, for example "high-frequency DCT energy is low *and* the LBP histogram is peaked". A linear model can only add up weighted features.
2. **Val and test agree** (90.88% val vs. 90.35% test for LightGBM). Choosing hyperparameters (and the early-stopping point) on val makes the val number slightly optimistic, but the test result confirms it did not overfit.
3. **JPEG compression barely matters.** LightGBM loses about 1 point even at quality 50.
4. **Blur hurts more, and it grows with strength.** LightGBM drops from 90.35% to 80.32% at sigma = 1.5. The SVM drops to 64.37%, and its errors become one-sided: it labels 6,383 of 10,000 real images as fake (`handcrafted_svm__blur_s1.5.json`). Blur removes the fine detail that LBP and the higher DCT coefficients pick up. Blurred real photos then look "too smooth", which the models have learned to associate with fakes.
5. **Generalisation to a new generator is weak for LightGBM.** On `extra_test` (CIFAR-100 real photos vs. Midjourney fakes, both 32x32 JPEG), LightGBM gets 54.50% and finds only 18 of the 100 fakes. The linear SVM does better, at 71.00% with 57 of 100 fakes found. The simpler model seems to overfit less to CIFAKE's specific generator. With only 200 images, each accuracy is uncertain by roughly +/- 7 points, so treat this as a trend rather than a precise number.

## 5. Parameter study

Code: `handcrafted/param_study.py`. Data: `results/handcrafted_params.csv`. Figure: `figures/handcrafted_params.png`.

We tested all 8 combinations of HOG cell size {8x8, 4x4} x LBP {on, off} x DCT {on, off}. To keep the study under about 30 minutes, each setting was trained on a stratified 30,000-image subset of the train split (seed 42) and scored on the val split. Hyperparameters were fixed to the step-3 choices (127 leaves; C = 0.1).

![Parameter study](../figures/handcrafted_params.png)

| Setting | Features | LightGBM val acc | SVM val acc | LightGBM train time |
|---|---|---|---|---|
| **HOG8 + LBP + DCT** | 526 | **88.49%** | **81.30%** | 72.2 s |
| HOG8 + DCT | 516 | 87.82% | 78.41% | 68.1 s |
| HOG8 + LBP | 334 | 81.87% | 76.47% | 37.6 s |
| HOG8 | 324 | 78.95% | 71.47% | 33.5 s |
| HOG4 + LBP + DCT | 1,966 | 87.12% | 81.13% | 274.6 s |
| HOG4 + DCT | 1,956 | 86.35% | 79.14% | 288.1 s |
| HOG4 + LBP | 1,774 | 80.34% | 76.43% | 248.4 s |
| HOG4 | 1,764 | 77.26% | 73.20% | 233.0 s |

- **DCT is the most useful feature.** Adding it to HOG raises LightGBM from 78.95% to 87.82% (+8.9 points). Frequency content is the strongest real-vs-fake cue in our feature set.
- **LBP helps, but less.** It adds +2.9 points on top of HOG alone, and only +0.7 once DCT is already there. Part of the texture information LBP captures seems to overlap with DCT.
- **Smaller HOG cells do not help.** 4x4 cells give 3.7x more features and train about 4x slower, yet accuracy is 1.4 points lower. On 32x32 images, 8x8 cells (the paper's choice) are enough.
- The full combination is the best setting for both classifiers, so it is the one used for the final models.
- **Limitation:** the fixed hyperparameters were tuned in step 3 for the default HOG8 + LBP + DCT setting, which may slightly favour it. The other settings were not re-tuned, to keep the study cheap.

## 6. Speed vs. accuracy

Source: `inference_time_per_image_ms` in `results/<method>__cifake_test.json` (measured inside `common/evaluate.py`), plus the breakdown in `results/handcrafted_training.json`.

| Method | cifake_test accuracy | ROC-AUC | Inference time per image |
|---|---|---|---|
| `handcrafted_lgbm` | 90.35% | 0.9686 | 1.44 ms |
| `handcrafted_svm` | 81.19% | 0.8953 | 1.40 ms |
| `resnet50_noaug` (Person 1) | 97.31% | 0.9972 | 4.65 ms |
| `resnet50_aug` (Person 1) | 96.98% | 0.9964 | 4.33 ms |

- Almost all of our inference time is feature extraction: about 1.35 ms per image, single core. The classifiers themselves take only 0.04 ms (LightGBM) and 0.01 ms (SVM) per image (`results/handcrafted_training.json`).
- The handcrafted models are about 3x faster than ResNet-50, need no GPU, and train in minutes on a laptop CPU. The cost is about 7 points of clean accuracy for LightGBM vs. ResNet-50 (90.35% vs. 97.31% for `resnet50_noaug` and 96.98% for `resnet50_aug`); the linear SVM is about 16 points behind.
- **Caveat:** the ResNet times were measured by Person 1, possibly on different hardware. Re-time all methods on one machine before drawing a firm speed conclusion.

## 7. Paper claims vs. our results

| Claim | Our result | Verdict |
|---|---|---|
| Handcrafted features + LightGBM reach ROC-AUC 0.9878 and F1 0.9447 on CIFAKE (mixed features) | ROC-AUC 0.9686, F1 0.9033 with only HOG + LBP + DCT | **Partly reproduced.** Close, but below the paper. We use 3 of their 7 feature families and a fixed 0.5 threshold instead of an F1-tuned one. |
| Fusing feature families beats any single family | Every feature we add improves val accuracy; the full HOG + LBP + DCT combination is best (88.49% vs. 78.95% for HOG alone) | **Reproduced** (within our 3 families) |
| Handcrafted features are competitive and cheap | 90.35% at 1.44 ms/image on CPU vs. about 97% at about 4.5 ms/image for ResNet-50; robust to JPEG; weak on a new generator | **Partly reproduced.** Cheap and reasonably accurate on CIFAKE, but clearly below a CNN, and LightGBM does not generalise to Midjourney fakes. |

## 8. Deviations from the paper (honest notes)

- **Feature families:** we use HOG, LBP and DCT only (our project brief). The paper's headline model also uses raw pixels, colour histograms, GLCM and wavelet features.
- **LBP bins:** the paper describes a 16-bin LBP histogram. Uniform LBP with P = 8 has only 10 distinct codes, so we use 10 bins. The extra 6 bins would always be empty.
- **Classifiers:** we compare LightGBM and a linear SVM. The paper has no SVM and also tests other tree ensembles, CatBoost, XGBoost, voting and stacking.
- **Training size:** our final models train on the full 90,000-image train split. The paper uses 50,000 images (45,000 train + 5,000 val). The parameter study uses a 30,000-image subset.
- **Threshold:** fixed at 0.5 for all project methods. The paper tunes its threshold on validation to maximise F1.
- **Metrics:** the paper reports PR-AUC, ROC-AUC, F1, MCC, balanced accuracy and Brier score. We report accuracy, precision, recall, F1, ROC-AUC and the confusion matrix (the shared project metrics). On our balanced test sets, accuracy equals balanced accuracy.
- **Extra test data:** the CIFAKE images, distorted sets and extra test set were rebuilt locally using Person 1's scripts and `splits/extra_test_sources.csv`. The 6 regenerated distorted CSVs are byte-identical to the committed ones, and `common/verify_data.py` passes. Image hashes for `extra_test` were not committed, so we cannot prove byte-level identity of those 200 images with Person 1's copy.

## 9. How to reproduce

From the repository root (details in `handcrafted/README.md`):

```bash
pip install -r requirements.txt -r handcrafted/requirements.txt
python handcrafted/prototype.py --n 500      # feature sanity check
python handcrafted/extract.py                # cache train/val features (~4 min)
python handcrafted/train.py                  # train + tune on val (~15 min)
python common/evaluate.py --method handcrafted_lgbm --split splits/test.csv --model-path models/handcrafted_lgbm.joblib
python common/evaluate.py --method handcrafted_svm  --split splits/test.csv --model-path models/handcrafted_svm.joblib
#   (repeat for the other 7 split CSVs)
python handcrafted/param_study.py            # parameter study on val (~30 min)
```
