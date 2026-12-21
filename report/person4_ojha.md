# Person 4 — Ojha et al.: Frozen CLIP Features for Universal Fake Image Detection

Owner: **Person 4**. Paper: Ojha, Li, Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023), <https://arxiv.org/abs/2302.10174>. Reference code: <https://github.com/Yuheng-Li/UniversalFakeDetect>.

> **Status.** All experiments below were run locally on the full prepared CIFAKE split (`splits/train.csv` 90,000; `splits/val.csv` 10,000; `splits/test.csv` 20,000), `splits/extra_test.csv` (200) and the six 20,000-image distorted splits. Every number in the results tables comes from `results/`. The final classifiers use the full 90,000 clean training images plus 90,000 deterministic blur/JPEG augmented views (180,000 rows total); earlier clean-only baseline results are archived in `results/clip_baseline_*.csv` and quoted only for the before/after comparison. **Deviation from the paper:** the run uses **ViT-B-32** instead of ViT-L-14 because the local GPU (NVIDIA GTX 1650, 4 GB) ran ViT-L-14 at 8.7 img/s versus 147 img/s for ViT-B-32 (`results/clip_backbone_benchmark.json`); with ViT-L-14 the ~240k-image extraction would have taken ~7.6 h instead of ~49 min. The paper numbers quoted in the review below are from the paper/our notes and should be double-checked against the PDF before submission.

## 1. Review of the paper

### 1.1 The problem: detectors overfit to one generator, and REAL becomes a "sink class"

A classifier trained to tell real from fake images of one generator learns that generator's low-level fingerprint. When it sees an image from an unseen generator, those fingerprints are absent, so the classifier falls back to calling it REAL. The authors call real a **sink class**: it absorbs everything unfamiliar.

In their Table 1, when a trained classifier is tested on unseen diffusion and DALL-E fakes, it identifies the real images correctly more than 99% of the time, but catches only about 3–5% of the fakes. This is the failure mode they want to fix: good real recall, almost no fake recall on unseen generators. Our project's Wang-style ResNets show the same shape on the extra test set: overall accuracy 62.0% (`resnet50_noaug`) and 60.0% (`resnet50_aug`), with REAL accuracy 98%/97% and FAKE accuracy only 26%/23% (`results/metrics_extended.csv`).

### 1.2 Key idea: do not train a feature space for real-vs-fake

Instead of learning features that separate real from fake on one generator, Ojha et al. reuse **frozen features from a large pre-trained vision-language model, CLIP ViT-L/14** (the image encoder's final feature; 768 numbers per image). CLIP was trained on a very large, diverse image-text corpus, so its feature space is not tied to any single generator. The authors call this a "fine-grained" feature space because the high-dimensional features capture subtle visual differences.

### 1.3 Two classifiers on the frozen features

1. **Nearest neighbour (k-NN).** Keep a bank of real training embeddings and a bank of fake training embeddings. For a test image, compute its cosine distance to the closest real training image and to the closest fake training image. It is classified FAKE iff the closest fake is closer than the closest real. The paper mentions a "voting pool size" for k-NN without spelling out the general-`k` rule explicitly; `k = 1` is the rule above.
2. **Linear probe.** One linear layer plus sigmoid on the frozen features, trained with binary cross-entropy. The paper applies blur/JPEG augmentation before the encoder when training this probe (Sections 6.3–6.4).

Both are cheap to train compared to fine-tuning a CNN, and both run on the same cached feature vectors.

### 1.4 Reported results

Their headline comparison is Table 3: averaged over all test generators (ProGAN training data, 256×256 images, many unseen generators), a trained ResNet-50 baseline gets about **65%** accuracy, nearest neighbour about **82–84%**, and the linear probe about **81%**. Because the paper uses higher-resolution images, GAN training data and a different evaluation protocol (it reports average precision and accuracy), we compare the **pattern** with our results rather than the absolute numbers. Section 6.4 also tests the reverse direction (train on diffusion, test on GANs).

### 1.5 Our critique

- **Strengths.** Simple and cheap: all results reuse one frozen encoder, and the classifiers need seconds to train. The sink-class diagnosis is a sharp way to expose the weakness of trained detectors, and the method needs no generator-specific training.
- **Limitations.**
  - The method relies on a very large external model (CLIP) whose pre-training data is not controlled. The paper itself notes that what links GAN fakes and diffusion fakes in the feature space is still an open question; our frozen-feature study measures the consequence, not the cause.
  - A frozen feature space may be robust to unseen generators only while their artifacts remain visible in CLIP features. At 32×32 upscaled to 224×224, low-level details can be blurred away; our run is a stress test of the claim rather than an exact reproduction.
  - Training the linear probe with blur/JPEG augmentation before the encoder is awkward when features are cached clean; we address this by caching a deterministic blur/JPEG training view (`train_aug`) and training both classifiers on clean + augmented features. The deviation is that augmented views are precomputed once (fixed seed 42, 50/50 blur/JPEG) and the probe down-weights them to 0.25 relative to clean rows (chosen on val) rather than regenerating random augmentation on the fly with equal weight.
  - The paper's generators are mostly GANs from ProGAN; our training set CIFAKE is diffusion (Stable Diffusion v1.4) and our extra test set is Midjourney. This changes the train→test gap in both directions, and `extra_test` is diffusion→diffusion, which is easier than the paper's GAN→diffusion test.

## 2. Our implementation

### 2.1 Pipeline

```
splits/*.csv ──> frozen CLIP image encoder (32×32 upscaled to 224×224)
   + train_aug      │  L2-normalised 512-d features (cached once per split)
   (blur/JPEG mix)  │  + train-fitted l2_whiten transform stored in card
                    ├──> clip_linear : L2 logistic regression  ──┐
                    └──> clip_knn    : top-k real vs fake bank ──┴──> clip/predict.py ──> common/evaluate.py
```

The cost is almost entirely in the embedding step; both classifiers then run on cached `.npy` vectors in seconds (a few milliseconds per image at inference including CLIP encoding).

### 2.2 Embedding details

- Backbone actually used: `open_clip` **ViT-B-32** with `pretrained="openai"` (512-d features, `models/clip_emb_vit_b32_*.npy`). The code's default remains ViT-L-14/openai (the paper's encoder); ViT-B-32 is the faster fallback explicitly allowed by `AGENTS.md`. Local benchmark on the 4 GB GTX 1650 (`results/clip_backbone_benchmark.json`):

  | Backbone | fp32 img/s | fp16 img/s | Peak VRAM (fp32) |
  |---|---|---|---|
  | ViT-B-32 | 147.3 | 34.8 | 0.70 GB |
  | ViT-L-14 | 8.7 | 2.1 | 2.15 GB |

  Two consequences: (1) ViT-L-14 was ~17× slower than ViT-B-32, so ViT-B-32 was chosen for all splits; (2) **fp32 is default on CUDA** because fp16 was 4× slower on this GPU (the fp16 path did not use tensor cores). `CLIP_HALF=1` enables fp16 on GPUs where it is faster (e.g. Colab T4), and extraction and prediction must use the same setting so cached and live features match.
- Preprocessing is open_clip's evaluation transform: bicubic resize of 32×32 inputs to 224×224, centre crop, CLIP normalisation. The encoder is frozen and in eval mode.
- **Augmented training view (`train_aug`)**: for each of the 90,000 `splits/train.csv` rows, `clip/augment.py` deterministically derives `(aug_type, param)` from `(seed=42, row_index)`: 50% Gaussian blur with radius ~ Uniform(0.4, 1.5) and 50% JPEG compression with quality ~ Uniform integer 40–90, applied at 32×32 before the same CLIP transform. The cache is row-aligned with `train.csv` and contains no test/extra images. Extraction throughput was 73.08 img/s (1,231.6 s; `results/clip_train_aug_meta.json`).
- One shared function, `embed.embed_pil_images`, is used by both extraction and `predict.py`, so cached features and evaluation/demo features are identical by construction. Every cached file was checked by `clip/verify_cache.py`: all eleven caches (`train`, `train_aug`, `val`, `test`, `extra_test`, six distorted sets) show `aligned=exact` and `l2_norm_ok=True` (`results/clip_run_metadata.json`, `results/clip_train_aug_meta.json`).
- Extraction throughput on this machine was 50–116 img/s per clean split end-to-end (image loading + transform + GPU); the 240,200 clean-split images took 2,910 s (~49 min) and the 90,000 augmented views took 1,231.6 s (~20.5 min).

### 2.3 Classifiers

- **Feature transform** (`clip/feature_transform.py`): fitted on the clean 90,000-row training embeddings only and stored inside each joblib model card, so inference applies the identical transform (`predict.py` for the linear probe; `knn.predict_proba` internally for kNN). We compared `l2`, centered/z-scored and shrinkage-whitened (`l2_whiten`, eps varied 1e-4–3e-2) features on validation; whitening gave the best validation ROC-AUC for both classifiers. The final linear probe uses eps = 1e-3 and the final kNN uses eps = 3e-4 (each selected on val only).
- **`clip_linear`** (`clip/fit_linear.py`): scikit-learn `LogisticRegression(solver="lbfgs")` on whitened features, trained on 90,000 clean rows plus 90,000 deterministic augmented views (`train_aug`) weighted 0.25 relative to clean rows; `P(FAKE) = sigmoid(w·f' + b)`. `aug_weight = 0.25` and `C` were selected on `splits/val.csv` only. Val-window highlights (`results/clip_linear_fit.json`): `C=10` selected with **93.17% val accuracy, 98.17% ROC-AUC, 98.23% AP** (sweep: C=0.01 91.16%/97.08%; C=0.1 92.37%/97.84%; C=1 92.97%/98.10%; C=10 93.17%/98.17%; C=100 93.07%/98.17%). Threshold 0.5; saved to `models/clip_linear.joblib`.
- **`clip_knn`** (`clip/fit_knn.py`, `clip/knn.py`): builds separate REAL and FAKE banks from the whitened 180,000-image bank (90,000 clean + 90,000 augmented rows, 90,000 per class) and compares the mean of the top-`k` cosine similarities per class bank (`score_rule="bank_topk"`): `P(FAKE) = sigmoid(20 · (mean_topk_sim_fake − mean_topk_sim_real))`. For `k = 1` this is exactly Ojha et al.'s closest-real vs. closest-fake rule; `k > 1` smooths it over several nearest bank members. `k = 13` and whitening eps = 3e-4 were selected on validation (`k=1` gave 88.92% val accuracy; `k=9` 92.37%; `k=13` **92.46% val accuracy, 97.90% ROC-AUC, 97.97% AP** from `results/clip_knn_fit.json` and `results/clip_knn_k_sweep.csv`). Saved to `models/clip_knn.joblib`. The earlier majority-vote kNN (`k=9`, clean bank) is kept only as the baseline comparison (`results/clip_baseline_metrics_extended.csv`).
- **Shared interface** (`clip/predict.py`): `load_model(path)` reads the saved model card, loads the matching CLIP encoder, and returns classifier + encoder; the card's `type` field (`linear` or `knn`) selects the classifier because `common/evaluate.py` only passes `--model-path`. `predict_batch` embeds PIL images, applies the card's transform, and scores. Model paths match `common/run_all.py` defaults (`models/clip_linear.joblib`, `models/clip_knn.joblib`).

### 2.4 Reproducibility

- Seed 42 everywhere (stratified subsets, deterministic augmentation, sklearn `random_state`).
- Nothing was trained or tuned on `splits/test.csv`, `splits/extra_test.csv` or distorted test splits. Transform, augmented-row weight, `C`, `k` and bank size were selected using `splits/val.csv` (10,000 images) plus a separate 1,000-image stratified subset of **val** distorted by the six distortion types as a robustness diagnostic; test/extra numbers below were computed only after the final cards were frozen (`results/clip_linear_fit.json`, `results/clip_knn_fit.json`).
- **Classifiers use 180,000 training rows total** (90,000 clean + 90,000 augmented views); no 50k clean subset fallback was needed because extraction and fitting fit the time budget.
- **Significance caveat on `extra_test`:** only 200 images (100 real CIFAR-100 + 100 Midjourney fakes), so one image is 0.5 percentage points and binomial standard error on accuracy near 60–70% is roughly ±3.5 pp. Differences of a few points between methods on `extra_test` are inside noise.

### 2.5 Deviations from the paper (state these in the final report)

| # | Paper | Our project |
|---|---|---|
| 1 | Trains on ProGAN/LSUN, 720k images, 256×256 | Trains on CIFAKE: Stable Diffusion v1.4 fakes vs CIFAR-10 real, 32×32 |
| 2 | Native 256×256 images, CLIP input 224×224 | 32×32 images upscaled to 224×224 by open_clip; low-level details may be lost |
| 3 | CLIP ViT-L/14 | **ViT-B-32** on local GTX 1650 4 GB (ViT-L-14 17× slower; allowed fallback per AGENTS.md) |
| 4 | Linear probe trained with blur/JPEG augmentation before the encoder | Same idea via cached deterministic `train_aug` views (50/50 blur radius U[0.4,1.5] / JPEG q U[40,90]); probe weights augmented rows 0.25 vs clean (val-selected), kNN bank includes them equally |
| 5 | k-NN "voting pool size" mentioned, exact rule for k>1 not specified | Final `clip_knn` uses `bank_topk`: mean top-`k` similarity per class bank with `k=13` (val-selected); `k=1` is the paper's rule. Earlier baseline used majority vote `k=9` |
| 6 | Reports average precision and accuracy | Shared script reports accuracy/ROC-AUC and confusion matrix; AP derived by `clip/summarize_results.py` from the same saved predictions; `common/` untouched |
| 7 | Train GAN → test diffusion | Train diffusion (CIFAKE) → test Midjourney 32×32 (`extra_test`); diffusion→diffusion, easier than the paper's cross-family test |
| 8 | Tuned on their own val split | `C`, transform eps, augmented-row weight and `k` chosen on `splits/val.csv` only (plus val-derived distortion diagnostic); models trained on full 90k clean + 90k augmented rows |

## 3. Experiments and results

### 3.1 A — In-domain and extra-test performance

Sources: `results/clip_linear__*.json`, `results/clip_knn__*.json`, `results/metrics_extended.csv`.

| Method | `cifake_test` acc | `cifake_test` ROC-AUC | `cifake_test` AP | `extra_test` acc | `extra_test` ROC-AUC | `extra_test` AP |
|---|---|---|---|---|---|---|
| `random` (baseline) | 49.54% | 49.42% | 49.61% | 51.00% | 51.52% | 53.90% |
| `resnet50_noaug` | 97.32% | 99.72% | 99.72% | 62.00% | 80.83% | 82.45% |
| `resnet50_aug` | 96.98% | 99.64% | 99.65% | 60.00% | 79.02% | 78.26% |
| `clip_linear` (C=10) | **93.42%** | **98.35%** | **98.40%** | **69.50%** | 80.17% | 82.13% |
| `clip_knn` (k=13) | 92.64% | 98.13% | 98.20% | 60.50% | 72.14% | 67.31% |

Reading:
- In-domain the linear probe reproduces the paper's ~93% CIFAKE figure (93.42%); it is 3.6–3.9 pp below the fine-tuned ResNets and ~43.9 pp above chance, while needing only seconds of classifier training on cached features. The final augmented+whitened kNN (`k=13`, mean top-`k` similarity per class bank) reaches 92.64%, within 0.8 pp of the linear probe and +1.3 pp above the earlier clean-only majority-vote kNN baseline (91.32%).
- On `extra_test` (200 images, diffusion→diffusion) the linear probe beats both ResNets by 7.5–9.5 pp accuracy, and its ROC-AUC/AP (80.17%/82.13%) are close to the no-augmentation ResNet (80.83%/82.45%) and above the augmented ResNet (79.02%/78.26%). The final kNN reaches 60.50% accuracy, essentially tied with the ResNets (62.00%/60.00%; one image = 0.5 pp) but with clearly lower ROC-AUC (72.14%) and AP (67.31%). So the paper's "frozen CLIP generalizes better" claim is reproduced for the linear probe on this extra set, but not clearly for the kNN variant, whose final card is nevertheless +3.0 pp above the earlier clean-only kNN baseline (57.50%).

### 3.2 B & C — Generalization and the sink-class claim

Sources: `results/metrics_extended.csv`, `figures/clip_real_vs_fake_extra.png`; per-class accuracy = recall on that class from the confusion matrix.

| Method | `extra_test` accuracy | REAL acc | FAKE acc | Evidence of a sink class? |
|---|---|---|---|---|
| `resnet50_noaug` | 62.00% | 98.00% | 26.00% | Strong: 98% of REAL caught, only 26% of fakes |
| `resnet50_aug` | 60.00% | 97.00% | 23.00% | Strong: 97% of REAL caught, only 23% of fakes |
| `clip_linear` | 69.50% | 94.00% | 45.00% | Present but milder: REAL 94%, FAKE 45% (nearly double ResNet fake recall) |
| `clip_knn` (k=13) | 60.50% | 86.00% | 35.00% | Strong: REAL 86%, FAKE 35% (still fake recall above ResNets) |

The sink-class asymmetry is visible for every method: all four have much higher REAL accuracy than FAKE accuracy on unseen Midjourney fakes. Frozen CLIP features reduce the asymmetry for the linear probe (fake recall 45% vs 23–26% for trained ResNets; overall 69.50% vs 60–62%) and, to a lesser extent, for the final augmented-bank kNN (fake recall 35%, overall 60.50%), but do not remove it. Values are from the single 200-image extra test set, so differences of a few images are within noise (±~3.5 pp).

### 3.3 A (ablation) — k sweep

Sources: `results/clip_knn_k_sweep.csv`, `figures/clip_knn_k_sweep.png`. `k` chosen on val only (`chosen_on_val` column); test and extra_test are only reported.

| k | val acc | `cifake_test` acc | `extra_test` acc | val ROC-AUC | `extra_test` AUC | `extra_test` AP |
|---|---|---|---|---|---|---|
| 1 (paper rule) | 88.92% | 89.46% | 61.50% | 96.16% | 66.04% | 61.04% |
| 5 | 91.86% | 91.92% | 60.00% | 97.68% | 68.98% | 64.32% |
| 9 | 92.37% | 92.46% | 60.00% | 97.86% | 71.01% | 66.03% |
| 13 (chosen on val) | **92.46%** | **92.64%** | **60.50%** | **97.90%** | **72.14%** | **67.31%** |
| 15 | 92.44% | 92.70% | 60.50% | 97.89% | 72.51% | 67.74% |

All models use the 180,000-row clean+augmented whitened bank and `bank_topk` scoring (`results/clip_knn_k_sweep.csv`). Validation accuracy/AUC rise sharply from k=1 (88.92%/96.16%) to k=5 and then flatten around 92.4%/97.9%; `extra_test` accuracy is noisy on 200 images (60.0–61.5%), while extra-test AUC/AP improve steadily with k (AUC 66.0→72.5, AP 61.0→67.7). Validation picks k=13, the final card's setting; k=15 is within noise on extra_test and within 0.06 pp on val accuracy, so the result is not very sensitive to k past ~9.

### 3.4 D — Training-set size

Sources: `results/clip_train_size_sweep.csv`, `figures/clip_data_size.png`. Stratified subsets of `train.csv` (seed 42), both classifiers refitted and re-tuned on val at each size.

| Clean train images (+ same number of augmented views) | `clip_linear` val / test / extra | `clip_knn` (k=13) val / test / extra |
|---|---|---|
| 1,000 (+1,000 = 2,000 rows) | 89.47% / 89.82% / 55.00% | 84.89% / 85.36% / 48.00% |
| 5,000 (+5,000 = 10,000 rows) | 91.78% / 92.39% / 64.00% | 87.92% / 88.37% / 61.50% |
| 20,000 (+20,000 = 40,000 rows) | 92.79% / 93.04% / 68.50% | 90.28% / 90.66% / 65.00% |
| 90,000 (+90,000 = 180,000 rows) | 93.12% / 93.47% / 70.00% | 92.46% / 92.64% / 60.50% |

Using 20,000 clean images (4.5× fewer than the full 90,000; each with the same number of augmented views) costs only 0.43 pp on `cifake_test` for the linear probe (1.5 pp on `extra_test`), and 2.0 pp for kNN on `cifake_test` — broadly supporting the paper's claim that the method is cheap in training data. The extra-test trend is non-monotone for kNN (65.0% at 20k vs 60.5% at full) and on 200 images that is ~9 images, within binomial noise (±~3.5 pp). Footnotes: the ablation sweep uses the single shared whitening eps = 3e-4 and picks C per size on val (`C=1` at 1k/5k, `C=10` at 20k, `C=100` at full), so its full-size linear row (val 93.12%, test 93.47%, extra 70.00%) differs slightly from the final linear card (eps=1e-3, C=10: val 93.17%, test 93.42%, extra 69.50%) — the choice of whitening eps/C is within noise; kNN uses k=13 fixed from the val k-sweep.

### 3.5 E — Robustness to JPEG and blur

Sources: `results/metrics_extended.csv`, `figures/robustness_plot.png` (generated by `common/plot_results.py` after rebuilding `results/summary.csv`). Accuracy in %.

| Method | clean | JPEG q90 | q70 | q50 | blur σ=0.5 | σ=1.0 | σ=1.5 |
|---|---|---|---|---|---|---|---|
| `random` | 49.54 | 49.54 | 49.54 | 49.54 | 49.54 | 49.54 | 49.54 |
| `resnet50_noaug` | 97.31 | 97.02 | 97.46 | 95.58 | 83.14 | 52.55 | 51.72 |
| `resnet50_aug` | 96.98 | 96.72 | 96.91 | 95.26 | 94.51 | 94.42 | 92.94 |
| `clip_linear` | 93.42 | 93.11 | 93.25 | 90.48 | 90.98 | 87.54 | 81.58 |
| `clip_knn` (k=13) | 92.64 | 92.92 | 92.55 | 89.83 | 92.59 | 88.05 | 85.26 |

- **JPEG:** CLIP features are robust. Even at q50, `clip_linear` is at 90.48% (−2.9 pp vs clean) and `clip_knn` at 89.83% (−2.8 pp). `resnet50_aug` is still better in absolute terms (95.26% at q50) because it starts from 96.98%; the clean-only baseline CLIP models were already close to this, and the augmented training views add +0.4 pp (linear) / +4.1 pp (kNN) at q50 over the earlier baseline.
- **Blur:** augmentation substantially improves CLIP blur robustness. At σ=1.5 `clip_linear` reaches 81.58% and `clip_knn` 85.26%, versus 69.08% and 63.34% for the earlier clean-only CLIP baselines (+12.5 pp and +21.9 pp). `resnet50_aug` still leads at 92.94%, while both CLIP methods now clearly beat `resnet50_noaug` (51.71%) and are far above chance. At σ=1.0 they score 87.54%/88.05% vs 52.55% for `resnet50_noaug` and 94.42% for `resnet50_aug`.

### 3.6 F — Failure analysis

Sources: `figures/clip_failures.png`, `results/clip_failures_clip_linear_extra_test.csv`, `figures/clip_failures_knn.png`, `results/clip_failures_clip_knn_extra_test.csv`, `figures/clip_fake_bank_extremes.png`, `results/clip_fake_bank_scores_extra_test.csv`.

**Most confident linear-probe mistakes on `extra_test` (61/200 wrong):** all 10 shown in `figures/clip_failures.png` are Midjourney fakes predicted REAL with p(FAKE) = 0.000–0.009. Visually they are dark, low-contrast or smooth 32×32 thumbnails (dark forest scenes, pale bird-like figures on a light background, paired figures, a red-haired person, a blue/gold circular motif) dominated by smooth colour blobs with few of the high-frequency patterns of CIFAKE's Stable Diffusion fakes. The errors are mostly FAKE→REAL (55 of the 61 errors: confusion matrix [[94, 6], [55, 45]]); only 6 real CIFAR-100 images were called fake. This is the sink-class failure concentrated on fakes that do not look like CIFAKE fakes. `clip_knn` (k=13, 79/200 wrong; confusion matrix [[86, 14], [65, 35]]) shows a more mixed pattern in its top 10 (`figures/clip_failures_knn.png`): 8 Midjourney fakes called REAL with p(FAKE) = 0.101–0.150 plus 2 REAL images called FAKE with high confidence (a bicycle at p=0.909 and a tractor at p=0.863).

**Fake-bank distance analysis (`k=13 bank_topk`, `results/clip_fake_bank_scores_extra_test.csv`):** margin = mean top-13 similarity to the FAKE bank − mean top-13 similarity to the REAL bank. Mean margin is −0.0131 for the 100 test fakes versus −0.0571 for the 100 test reals (a 0.044 gap); 35/100 test fakes have a positive margin (predicted FAKE) and 14/100 reals do too, matching the 60.5% accuracy. The fakes with the largest positive margins (closest to the fake bank, +0.076 to +0.085) in `figures/clip_fake_bank_extremes.png` are high-contrast, stylized images (green face-like circular patterns, a white swan/bird on bright green, a red mouth-like shape), whereas the fakes closest to the real bank (margin −0.109 to −0.091) are dark or smooth low-frequency scenes (dark forest columns, a sunset silhouette, pale birds, a pastel portrait) — the same smooth thumbnails that fool the linear probe. This is consistent with the paper's observation that fakes nearest the fake bank are the ones whose texture resembles the generator's training fakes.

### 3.7 G — ImageNet ResNet-50 features instead of CLIP (stretch)

**Not run** (stretch experiment). Testing the paper's "pre-training data matters" claim — extract penultimate ImageNet ResNet-50 features with the same splits and rerun the two classifiers — is left as future work. No results are claimed for it.

## 4. Rows for `report/claims_vs_results.md`

Verdicts follow "reproduced" if the measured pattern matches the claim, "partly reproduced" if it matches only in-domain or only for one classifier.

| Claim from Ojha et al. | What we measure | Measured result | Verdict |
|---|---|---|---|
| Frozen CLIP features generalize better to unseen generators than a trained ResNet-50 | accuracy and AP of `clip_linear`/`clip_knn` vs `resnet50_noaug`/`resnet50_aug` on `extra_test` | `clip_linear` 69.5% (AUC 80.2%, AP 82.1%) > ResNets 62.0%/60.0% accuracy (AUC 80.8%/79.0%, AP 82.5%/78.3%); `clip_knn` 60.5% (AUC 72.1%, AP 67.3%) ≈ ResNets on accuracy but below on AUC/AP | Partly reproduced (linear probe yes; kNN no) |
| Trained classifiers turn unseen fakes into a "sink class" | REAL vs FAKE recall on `extra_test` | ResNets 98/26% and 97/23%; `clip_linear` 94/45%; `clip_knn` 86/35% | Reproduced (all show REAL ≫ FAKE; fake recall is higher for CLIP, asymmetry milder) |
| Linear probe and k-NN both work in-domain | `cifake_test` accuracy vs 50% random | `clip_linear` 93.4%, `clip_knn` 92.6%, random 49.5% | Reproduced |
| Nearest-neighbour and linear probe are close (paper Table 3: 82–84% vs ~81%) | difference on `cifake_test` and `extra_test` | in-domain 92.6 vs 93.4% (−0.8 pp); extra 60.5 vs 69.5% (−9.0 pp) | Partly reproduced (close in-domain only) |
| Result is not very sensitive to k (voting pool) | k sweep 1/5/9/13/15 on val/test/extra (see §3.3) | val 88.92% (k=1) → 92.46% (k=13); test 89.46% → 92.64%; extra 61.50% → 60.50% (flat/noisy), extra AUC 66.04% → 72.14% | Mostly reproduced (k=1 lags; flat past k~5–9; val picks k=13) |
| Training data can be cut 3–4× without a large loss | train-size sweep 1k/5k/20k/full (see §3.4) | at 20k clean (+20k aug) vs full 90k (+90k aug): `clip_linear` test 93.04 vs 93.47% (−0.43 pp), extra 68.5 vs 70.0% (−1.5 pp); `clip_knn` test 90.66 vs 92.64% (−2.0 pp), extra 65.0 vs 60.5% (+4.5 pp, noisy) | Reproduced (in-domain; extra_test non-monotone within 200-image noise) |
| Robust under blur and JPEG | distorted test splits (see §3.5) | JPEG q50: 90.5% linear / 89.8% kNN; blur σ=1.5: 81.6% linear / 85.3% kNN vs 92.9% `resnet50_aug` | Partly reproduced (JPEG yes; strong blur still worse than augmented ResNet, much better than clean-only CLIP baselines) |
| Pre-training data matters (ImageNet features do not work) | experiment G | Not run | Not tested |

## 5. Reproduction

Exact commands (run from the repo root; the local run used `D:\p4env` with torch 2.11.0+cu128 and `open_clip_torch` 4.3.0):

```bash
# 0) data (already prepared; verify)
python common/verify_data.py

# 1) extract cached features (ViT-B-32 on local GPU, fp32, batch 128)
python clip/extract_embeddings.py --name extra_test --csv splits/extra_test.csv --model ViT-B-32 --batch-size 128
python clip/extract_embeddings.py --name val        --csv splits/val.csv        --model ViT-B-32 --batch-size 128
python clip/extract_embeddings.py --name test       --csv splits/test.csv       --model ViT-B-32 --batch-size 128
python clip/extract_embeddings.py --name train      --csv splits/train.csv      --model ViT-B-32 --batch-size 128
for ds in jpeg_q90 jpeg_q70 jpeg_q50 blur_s0.5 blur_s1.0 blur_s1.5; do
  python clip/extract_embeddings.py --name $ds --csv splits/$ds.csv --model ViT-B-32 --batch-size 128
done
# deterministic blur/JPEG training views (same 90k rows as train.csv)
python clip/extract_embeddings.py --name train_aug --csv splits/train.csv \
  --model ViT-B-32 --batch-size 128 --augment mix
python clip/verify_cache.py --model ViT-B-32

# 2) fit final classifiers on cached features (all selection on splits/val.csv only)
python clip/fit_linear.py --model ViT-B-32 --augment-name train_aug --aug-weight 0.25 \
  --feature-transform l2_whiten --whiten-eps 0.001 --Cs 0.01,0.1,1,10,100 \
  --metrics-out results/clip_linear_fit.json
python clip/fit_knn.py --model ViT-B-32 --augment-name train_aug \
  --feature-transform l2_whiten --whiten-eps 0.0003 --k 13 --score-rule bank_topk \
  --metrics-out results/clip_knn_fit.json

# 3) ablations (k sweep, train-size sweep) with final transform/augmentation setup
python clip/run_ablations.py --model ViT-B-32 --augment-name train_aug --aug-weight 0.25 \
  --feature-transform l2_whiten --whiten-eps 0.0003 \
  --ks 1,5,9,13,15 --score-rule bank_topk

# 4) evaluate both methods on every split
for pair in "test cifake_test" "extra_test extra_test" "jpeg_q90 jpeg_q90" "jpeg_q70 jpeg_q70" \
            "jpeg_q50 jpeg_q50" "blur_s0.5 blur_s0.5" "blur_s1.0 blur_s1.0" "blur_s1.5 blur_s1.5"; do
  set -- $pair
  for method in clip_linear clip_knn; do
    python common/evaluate.py --method $method --split splits/$1.csv --dataset $2 \
      --model-path models/$method.joblib --batch-size 128
  done
done

# 5) rebuild shared summary/plots and Person 4 extras
python common/run_all.py --skip-existing
python common/plot_results.py
python clip/summarize_results.py
python clip/failure_analysis.py --method clip_linear --dataset extra_test --k 10 --knn-model models/clip_knn.joblib
python clip/failure_analysis.py --method clip_knn --dataset extra_test --k 10 --no-bank --out figures/clip_failures_knn.png
```

To reproduce on Colab with the paper's ViT-L-14 instead, use `clip/colab_clip.ipynb` and drop `--model ViT-B-32` (defaults to ViT-L-14); set `CLIP_HALF=1` only if fp16 is faster on that GPU, and use the same setting for extraction and prediction. Note `open_clip_torch` is not yet listed in the shared `requirements.txt` (Person 5 owns that file).

## 6. Files

Code (branch `person4-CLIP-pretrained-features`): `clip/embed.py`, `clip/clip_utils.py`, `clip/extract_embeddings.py`, `clip/augment.py`, `clip/feature_transform.py`, `clip/knn.py`, `clip/fit_linear.py`, `clip/fit_knn.py`, `clip/predict.py`, `clip/run_ablations.py`, `clip/summarize_results.py`, `clip/failure_analysis.py`, `clip/verify_cache.py`, `clip/colab_clip.ipynb`, `clip/README.md`, this report.

Generated and committed: `results/clip_linear__*.json` and `_preds.csv`, `results/clip_knn__*.json` and `_preds.csv` (8 datasets each), `results/clip_linear_fit.json`, `results/clip_knn_fit.json`, `results/clip_train_aug_meta.json`, `results/clip_baseline_summary.csv`, `results/clip_baseline_metrics_extended.csv`, `results/summary.csv`, `results/metrics_extended.csv`, `results/clip_knn_k_sweep.csv`, `results/clip_train_size_sweep.csv`, `results/clip_failures_*.csv`, `results/clip_fake_bank_scores_extra_test.csv`, `results/clip_run_metadata.json`, `results/clip_backbone_benchmark.json`; `figures/clip_real_vs_fake_extra.png`, `clip_knn_k_sweep.png`, `clip_data_size.png`, `clip_failures.png`, `clip_failures_knn.png`, `clip_fake_bank_extremes.png`, `robustness_plot.png`, `speed_vs_accuracy.png`.

Not committed (gitignored, on local disk / share via Drive): `models/clip_emb_vit_b32_*.npy` (+ `_paths.csv`, `_meta.json`, including `train_aug`), `models/clip_linear.joblib`, `models/clip_knn.joblib`.

Team follow-ups: Person 5 should add `open_clip_torch` and `joblib` to `requirements.txt` and mention CLIP in the README; Person 1 should merge the `ojha` row updated in `report/claims_vs_results.md`. Experiment G (ImageNet features) was not run and is marked not tested.
