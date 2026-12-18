# Person 4 — Ojha et al.: Frozen CLIP Features for Universal Fake Image Detection

Owner: **Person 4**. Paper: Ojha, Li, Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023), <https://arxiv.org/abs/2302.10174>. Reference code: <https://github.com/Yuheng-Li/UniversalFakeDetect>.

> **Status.** All experiments below were run locally on the full prepared CIFAKE split (`splits/train.csv` 90,000; `splits/val.csv` 10,000; `splits/test.csv` 20,000), `splits/extra_test.csv` (200) and the six 20,000-image distorted splits. Every number in the results tables comes from `results/`. **Deviation from the paper:** the run uses **ViT-B-32** instead of ViT-L-14 because the local GPU (NVIDIA GTX 1650, 4 GB) ran ViT-L-14 at 8.7 img/s versus 147 img/s for ViT-B-32 (`results/clip_backbone_benchmark.json`); with ViT-L-14 the ~240k-image extraction would have taken ~7.6 h instead of ~49 min. The paper numbers quoted in the review below are from the paper/our notes and should be double-checked against the PDF before submission.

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
  - Training the linear probe with blur/JPEG augmentation before the encoder is not possible when features are cached clean; our probe is trained on clean features only.
  - The paper's generators are mostly GANs from ProGAN; our training set CIFAKE is diffusion (Stable Diffusion v1.4) and our extra test set is Midjourney. This changes the train→test gap in both directions, and `extra_test` is diffusion→diffusion, which is easier than the paper's GAN→diffusion test.

## 2. Our implementation

### 2.1 Pipeline

```
splits/*.csv ──> frozen CLIP image encoder (32×32 upscaled to 224×224)
                      │  L2-normalised 512-d features (cached once per split)
                      ├──> clip_linear : L2 logistic regression  ──┐
                      └──> clip_knn    : nearest real vs fake bank ──┴──> clip/predict.py ──> common/evaluate.py
```

The cost is almost entirely in the embedding step; both classifiers then run on cached `.npy` vectors in seconds.

### 2.2 Embedding details

- Backbone actually used: `open_clip` **ViT-B-32** with `pretrained="openai"` (512-d features, `models/clip_emb_vit_b32_*.npy`). The code's default remains ViT-L-14/openai (the paper's encoder); ViT-B-32 is the faster fallback explicitly allowed by `AGENTS.md`. Local benchmark on the 4 GB GTX 1650 (`results/clip_backbone_benchmark.json`):

  | Backbone | fp32 img/s | fp16 img/s | Peak VRAM (fp32) |
  |---|---|---|---|
  | ViT-B-32 | 147.3 | 34.8 | 0.70 GB |
  | ViT-L-14 | 8.7 | 2.1 | 2.15 GB |

  Two consequences: (1) ViT-L-14 was ~17× slower than ViT-B-32, so ViT-B-32 was chosen for all splits; (2) **fp32 is default on CUDA** because fp16 was 4× slower on this GPU (the fp16 path did not use tensor cores). `CLIP_HALF=1` enables fp16 on GPUs where it is faster (e.g. Colab T4), and extraction and prediction must use the same setting so cached and live features match.
- Preprocessing is open_clip's evaluation transform: bicubic resize of 32×32 inputs to 224×224, centre crop, CLIP normalisation. The encoder is frozen and in eval mode.
- One shared function, `embed.embed_pil_images`, is used by both extraction and `predict.py`, so cached features and evaluation/demo features are identical by construction. Every cached file was checked before fitting by `clip/verify_cache.py`: all ten splits show `aligned=exact` (same rows, paths and labels as the split CSV) and `l2_norm_ok=True`.
- Extraction throughput on this machine was 50–116 img/s per split end-to-end (image loading + transform + GPU); 240,200 images took 2,910 s (~49 min; per-split details in `results/clip_run_metadata.json`).

### 2.3 Classifiers

- **`clip_linear`** (`clip/fit_linear.py`): scikit-learn `LogisticRegression(solver="lbfgs")` on L2-normalised 512-d features, `P(FAKE) = sigmoid(w·f + b)`. `C` was chosen from `{0.01, 0.1, 1, 10}` by validation ROC-AUC on `splits/val.csv` only. Selected **C = 10**; val sweep: C=0.01 → 83.70% acc / 91.71% AUC; C=0.1 → 89.36% / 96.00%; C=1 → 92.13% / 97.55%; C=10 → 93.08% / 98.03% (AP 98.07%). Trained on the full 90,000-row `splits/train.csv` (50k fallback was not needed because extraction was fast enough); threshold 0.5; saved to `models/clip_linear.joblib`.
- **`clip_knn`** (`clip/fit_knn.py`, `clip/knn.py`): `k = 1` is the paper's rule: `P(FAKE) = sigmoid(20 · (max_sim_fake − max_sim_real))`, so threshold 0.5 is exactly "fake iff the closest fake is closer than the closest real" (`tau = 20` only affects confidence, not accuracy or ROC-AUC). For `k > 1`, majority vote among the `k` nearest training images overall; the probability is the FAKE vote fraction. `k` was selected on `splits/val.csv` only: **k = 9** won (val accuracy 91.13% vs 88.56% for k=1), so `models/clip_knn.joblib` uses k=9 with the full 90,000-image bank; a k=1 card (`models/clip_knn_k1.joblib`) is kept for the bank-extremes failure figure, which is defined for the paper's k=1 rule.
- **Shared interface** (`clip/predict.py`): `load_model(path)` reads the saved model card, loads the matching CLIP encoder, and returns classifier + encoder; the card's `type` field (`linear` or `knn`) selects the classifier because `common/evaluate.py` only passes `--model-path`. `predict_batch` embeds PIL images and applies the classifier. Model paths match `common/run_all.py` defaults (`models/clip_linear.joblib`, `models/clip_knn.joblib`).

### 2.4 Reproducibility

- Seed 42 everywhere (stratified subsets, sklearn `random_state`).
- Nothing was trained or tuned on `splits/test.csv`, `splits/extra_test.csv` or distorted splits. The linear `C` grid and kNN `k` grid are evaluated on `splits/val.csv`; test/extra numbers below are reported once.
- **Significance caveat on `extra_test`:** only 200 images (100 real CIFAR-100 + 100 Midjourney fakes), so one image is 0.5 percentage points and binomial standard error on accuracy near 60–70% is roughly ±3.5 pp. Differences of a few points between methods on `extra_test` are inside noise.

### 2.5 Deviations from the paper (state these in the final report)

| # | Paper | Our project |
|---|---|---|
| 1 | Trains on ProGAN/LSUN, 720k images, 256×256 | Trains on CIFAKE: Stable Diffusion v1.4 fakes vs CIFAR-10 real, 32×32 |
| 2 | Native 256×256 images, CLIP input 224×224 | 32×32 images upscaled to 224×224 by open_clip; low-level details may be lost |
| 3 | CLIP ViT-L/14 | **ViT-B-32** on local GTX 1650 4 GB (ViT-L-14 17× slower; allowed fallback per AGENTS.md) |
| 4 | Linear probe trained with blur/JPEG augmentation before the encoder | Cached clean features only, so no augmentation during probe training |
| 5 | k-NN "voting pool size" mentioned, exact rule for k>1 not specified | k=1 is the closest-real-vs-closest-fake rule; k>1 = majority vote among k nearest overall (our interpretation); final k=9 chosen on val |
| 6 | Reports average precision and accuracy | Shared script reports accuracy/ROC-AUC and confusion matrix; AP derived by `clip/summarize_results.py` from the same saved predictions; `common/` untouched |
| 7 | Train GAN → test diffusion | Train diffusion (CIFAKE) → test Midjourney 32×32 (`extra_test`); diffusion→diffusion, easier than the paper's cross-family test |
| 8 | Tuned on their own val split | `C` and `k` chosen on `splits/val.csv`; models trained on full 90k `splits/train.csv` (50k fallback not needed) |

## 3. Experiments and results

### 3.1 A — In-domain and extra-test performance

Sources: `results/clip_linear__*.json`, `results/clip_knn__*.json`, `results/metrics_extended.csv`.

| Method | `cifake_test` acc | `cifake_test` ROC-AUC | `cifake_test` AP | `extra_test` acc | `extra_test` ROC-AUC | `extra_test` AP |
|---|---|---|---|---|---|---|
| `random` (baseline) | 49.54% | 49.42% | 49.61% | 51.00% | 51.52% | 53.90% |
| `resnet50_noaug` | 97.32% | 99.72% | 99.72% | 62.00% | 80.83% | 82.45% |
| `resnet50_aug` | 96.98% | 99.64% | 99.65% | 60.00% | 79.02% | 78.26% |
| `clip_linear` (C=10) | **93.21%** | **98.25%** | **98.27%** | **70.00%** | **81.82%** | **84.56%** |
| `clip_knn` (k=9) | 91.32% | 97.01% | 96.41% | 57.50% | 68.38% | 63.68% |

Reading:
- In-domain the linear probe reproduces the paper's ~93% CIFAKE figure (93.21%); it is 4.1 pp below the fine-tuned ResNets and 4.2 pp above chance, while needing only seconds of classifier training on cached features.
- On `extra_test` the linear probe beats both ResNets by 8–10 pp accuracy and ~2–3 pp ROC-AUC/AP. The kNN (k=9) does **not**: 57.5% accuracy, below both ResNets (62%/60%), although its `extra_test` AP is 63.7%. So the paper's "frozen CLIP generalizes better" claim is reproduced for the linear probe on this extra set, but not for the kNN variant. Note the extra set is diffusion→diffusion and only 200 images.

### 3.2 B & C — Generalization and the sink-class claim

Sources: `results/metrics_extended.csv`, `figures/clip_real_vs_fake_extra.png`; per-class accuracy = recall on that class from the confusion matrix.

| Method | `extra_test` accuracy | REAL acc | FAKE acc | Evidence of a sink class? |
|---|---|---|---|---|
| `resnet50_noaug` | 62.00% | 98.00% | 26.00% | Strong: 98% of REAL caught, only 26% of fakes |
| `resnet50_aug` | 60.00% | 97.00% | 23.00% | Strong: 97% of REAL caught, only 23% of fakes |
| `clip_linear` | 70.00% | 93.00% | 47.00% | Present but milder: REAL 93%, FAKE 47% (nearly double ResNet fake recall) |
| `clip_knn` (k=9) | 57.50% | 89.00% | 26.00% | Strong: REAL 89%, FAKE 26% |

The sink-class asymmetry is visible for every method: all four have much higher REAL accuracy than FAKE accuracy on unseen Midjourney fakes. Frozen CLIP features reduce the asymmetry for the linear probe (fake recall 47% vs 23–26% for trained ResNets; overall 70% vs 60–62%), but do not remove it. kNN k=9 has the same fake recall as the trained ResNets (26%) and lower overall accuracy.

### 3.3 A (ablation) — k sweep

Sources: `results/clip_knn_k_sweep.csv`, `figures/clip_knn_k_sweep.png`. `k` chosen on val only (`chosen_on_val` column); test and extra_test are only reported.

| k | val acc | `cifake_test` acc | `extra_test` acc | val ROC-AUC | `extra_test` AP |
|---|---|---|---|---|---|
| 1 (paper rule) | 88.56% | 89.63% | 54.50% | 95.63% | 58.70% |
| 3 | 90.41% | 90.90% | 55.50% | 95.05% | 57.29% |
| 5 | 91.05% | 91.48% | 55.50% | 96.07% | 60.99% |
| 9 (chosen on val) | **91.13%** | **91.32%** | **57.50%** | **96.76%** | **63.68%** |

Accuracy is fairly stable across k (89.6–91.3% on `cifake_test`, 54.5–57.5% on `extra_test`); larger k gives a modest but consistent gain on val and extra_test. The final `clip_knn` card uses k=9.

### 3.4 D — Training-set size

Sources: `results/clip_train_size_sweep.csv`, `figures/clip_data_size.png`. Stratified subsets of `train.csv` (seed 42), both classifiers refitted and re-tuned on val at each size.

| Train images | `clip_linear` val / test / extra | `clip_knn` val / test / extra |
|---|---|---|
| 1,000 | 87.97% / 88.42% / 66.00% | 81.38% / 81.56% / 57.00% |
| 5,000 | 90.75% / 91.41% / 67.00% | 85.71% / 86.08% / 62.50% |
| 20,000 | 92.32% / 92.71% / 68.50% | 88.77% / 89.14% / 59.00% |
| 90,000 (full) | 93.08% / 93.21% / 70.00% | 91.13% / 91.32% / 57.50% |

Using 20,000 images (4.5× less than full) costs only 0.50 pp on `cifake_test` for the linear probe (1.5 pp on `extra_test`), and 2.2 pp for kNN — broadly supporting the paper's claim that the method is cheap in training data. The extra-test trend is non-monotone for kNN (62.5% at 5k vs 57.5% at 90k), but on 200 images that is ~10 images, within noise.

### 3.5 E — Robustness to JPEG and blur

Sources: `results/metrics_extended.csv`, `figures/robustness_plot.png` (generated by `common/plot_results.py` after rebuilding `results/summary.csv`). Accuracy in %.

| Method | clean | JPEG q90 | q70 | q50 | blur σ=0.5 | σ=1.0 | σ=1.5 |
|---|---|---|---|---|---|---|---|
| `random` | 49.54 | 49.54 | 49.54 | 49.54 | 49.54 | 49.54 | 49.54 |
| `resnet50_noaug` | 97.31 | 97.02 | 97.46 | 95.58 | 83.14 | 52.55 | 51.72 |
| `resnet50_aug` | 96.98 | 96.72 | 96.91 | 95.26 | 94.51 | 94.42 | 92.94 |
| `clip_linear` | 93.21 | 92.97 | 92.98 | 90.11 | 89.38 | 77.77 | 69.08 |
| `clip_knn` (k=9) | 91.32 | 91.46 | 90.76 | 85.69 | 90.03 | 74.18 | 63.34 |

- **JPEG:** CLIP features are robust. Even at q50, `clip_linear` is at 90.11% (−3.1 pp vs clean) and `clip_knn` at 85.69% (−5.6 pp). `resnet50_aug` is better in absolute terms (95.26% at q50) because it starts from 96.98%.
- **Blur:** CLIP features are less robust to blur than the blur-augmented ResNet. At σ=1.5 `clip_linear` drops to 69.08% and `clip_knn` to 63.34%, while `resnet50_aug` stays at 92.94%. The probe was trained on clean features only, so this is the expected cost of skipping the paper's augmentation step. Both CLIP methods still beat `resnet50_noaug` for σ ≤ 1.0 (77.77% vs 52.55% at σ=1.0) and are far above chance at σ=1.5.

### 3.6 F — Failure analysis

Sources: `figures/clip_failures.png`, `results/clip_failures_clip_linear_extra_test.csv`, `figures/clip_failures_knn.png`, `results/clip_failures_clip_knn_extra_test.csv`, `figures/clip_fake_bank_extremes.png`, `results/clip_fake_bank_scores_extra_test.csv`.

**Most confident linear-probe mistakes on `extra_test` (60/200 wrong):** all 10 shown in `figures/clip_failures.png` are Midjourney fakes predicted REAL with p(FAKE) = 0.000–0.001. Visually they are clean, smoothly shaded images (female portraits, a bird, a snow scene, a cat-like animal) whose 32×32 thumbnails look more like CIFAR-10 real photos than like CIFAKE's Stable Diffusion images; several are 32×32 downsamples of Midjourney outputs with few high-frequency artifacts. The errors are almost entirely FAKE→REAL (53 of the 60 errors: confusion matrix [[93, 7], [53, 47]]); only 7 real CIFAR-100 images were called fake. This is the sink-class failure concentrated on fakes that do not look like CIFAKE fakes. `clip_knn` (k=9, 85/200 wrong) shows the same pattern; its 10 most confident mistakes are all Midjourney fakes called REAL with 0/9 fake votes (`figures/clip_failures_knn.png`).

**Fake-bank distance analysis (k=1, `results/clip_fake_bank_scores_extra_test.csv`):** mean margin `sim_fake − sim_real` is −0.0063 for the 100 test fakes and −0.0114 for the 100 test reals; only 24/100 test fakes have a positive margin (predicted FAKE) and 15/100 reals also have a positive margin. That is, the k=1 bank separates the two extra-test classes only weakly, consistent with 54.5% accuracy. The fakes with the largest positive margins (closest to the fake bank, margin +0.012 to +0.021) are the stylized/cartoonish images (e.g. a dark red abstract face, a white swan on green, tree silhouettes) in `figures/clip_fake_bank_extremes.png` — these are the ones the bank recognises as fake-like; the fakes closest to the real bank (margin −0.026 to −0.039) include the smooth 32×32 photographs that also fool the linear probe. This is consistent with the paper's observation that fakes nearest the fake bank are the ones whose texture resembles the generator's training fakes.

### 3.7 G — ImageNet ResNet-50 features instead of CLIP (stretch)

**Not run** (stretch experiment). Testing the paper's "pre-training data matters" claim — extract penultimate ImageNet ResNet-50 features with the same splits and rerun the two classifiers — is left as future work. No results are claimed for it.

## 4. Rows for `report/claims_vs_results.md`

Verdicts follow "reproduced" if the measured pattern matches the claim, "partly reproduced" if it matches only in-domain or only for one classifier.

| Claim from Ojha et al. | What we measure | Measured result | Verdict |
|---|---|---|---|
| Frozen CLIP features generalize better to unseen generators than a trained ResNet-50 | accuracy and AP of `clip_linear`/`clip_knn` vs `resnet50_noaug`/`resnet50_aug` on `extra_test` | `clip_linear` 70.0% (AP 84.6%) > ResNets 62.0%/60.0% (AP 82.5%/78.3%); `clip_knn` 57.5% (AP 63.7%) < ResNets | Partly reproduced (linear probe yes; kNN no) |
| Trained classifiers turn unseen fakes into a "sink class" | REAL vs FAKE recall on `extra_test` | ResNets 98/26% and 97/23%; `clip_linear` 93/47%; `clip_knn` 89/26% | Reproduced (all show REAL ≫ FAKE; CLIP linear is milder) |
| Linear probe and k-NN both work in-domain | `cifake_test` accuracy vs 50% random | `clip_linear` 93.2%, `clip_knn` 91.3%, random 49.5% | Reproduced |
| Nearest-neighbour and linear probe are close (paper Table 3: 82–84% vs ~81%) | difference on `cifake_test` and `extra_test` | in-domain 91.3 vs 93.2% (−1.9 pp); extra 57.5 vs 70.0% (−12.5 pp) | Partly reproduced (close in-domain only) |
| Result is not very sensitive to k (voting pool) | k sweep 1/3/5/9 on val/test/extra | `cifake_test` 89.6→91.3%; `extra_test` 54.5→57.5%; val picks k=9 | Mostly reproduced (small monotone gain) |
| Training data can be cut 3–4× without a large loss | train-size sweep 1k/5k/20k/full | at 20k vs 90k: `clip_linear` test 92.71 vs 93.21% (−0.5 pp), `clip_knn` 89.14 vs 91.32% (−2.2 pp) | Reproduced |
| Robust under blur and JPEG | distorted test splits | JPEG q50: 90.1% linear; blur σ=1.5: 69.1% linear / 63.3% kNN vs 92.9% `resnet50_aug` | Partly reproduced (JPEG yes; strong blur worse than augmented ResNet) |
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
python clip/verify_cache.py --model ViT-B-32

# 2) fit classifiers on cached features
python clip/fit_linear.py --model ViT-B-32                 # picks C=10 on val -> models/clip_linear.joblib
python clip/fit_knn.py --model ViT-B-32 --k 9              # picks k=9 on val -> models/clip_knn.joblib
python clip/fit_knn.py --model ViT-B-32 --k 1 --out models/clip_knn_k1.joblib  # for bank-extremes figure

# 3) ablations (A k sweep, D train-size sweep)
python clip/run_ablations.py --model ViT-B-32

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
python clip/failure_analysis.py --method clip_linear --dataset extra_test --k 10 --knn-model models/clip_knn_k1.joblib
python clip/failure_analysis.py --method clip_knn --dataset extra_test --k 10 --no-bank --out figures/clip_failures_knn.png
```

To reproduce on Colab with the paper's ViT-L-14 instead, use `clip/colab_clip.ipynb` and drop `--model ViT-B-32` (defaults to ViT-L-14); set `CLIP_HALF=1` only if fp16 is faster on that GPU, and use the same setting for extraction and prediction. Note `open_clip_torch` is not yet listed in the shared `requirements.txt` (Person 5 owns that file).

## 6. Files

Code (branch `person4-CLIP-pretrained-features`): `clip/embed.py`, `clip/clip_utils.py`, `clip/extract_embeddings.py`, `clip/knn.py`, `clip/fit_linear.py`, `clip/fit_knn.py`, `clip/predict.py`, `clip/run_ablations.py`, `clip/summarize_results.py`, `clip/failure_analysis.py`, `clip/verify_cache.py`, `clip/colab_clip.ipynb`, `clip/README.md`, this report.

Generated and committed: `results/clip_linear__*.json` and `_preds.csv`, `results/clip_knn__*.json` and `_preds.csv` (8 datasets each), `results/summary.csv`, `results/metrics_extended.csv`, `results/clip_knn_k_sweep.csv`, `results/clip_train_size_sweep.csv`, `results/clip_failures_*.csv`, `results/clip_fake_bank_scores_extra_test.csv`, `results/clip_run_metadata.json`, `results/clip_backbone_benchmark.json`; `figures/clip_real_vs_fake_extra.png`, `clip_knn_k_sweep.png`, `clip_data_size.png`, `clip_failures.png`, `clip_failures_knn.png`, `clip_fake_bank_extremes.png`, `robustness_plot.png`, `speed_vs_accuracy.png`.

Not committed (gitignored, on local disk / share via Drive): `models/clip_emb_vit_b32_*.npy` (+ `_paths.csv`, `_meta.json`), `models/clip_linear.joblib`, `models/clip_knn.joblib`, `models/clip_knn_k1.joblib`.

Team follow-ups: Person 5 should add `open_clip_torch` and `joblib` to `requirements.txt` and mention CLIP in the README; Person 1 should merge the `ojha` row updated in `report/claims_vs_results.md`. Experiment G (ImageNet features) was not run and is marked not tested.
