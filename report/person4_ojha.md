# Person 4 — Ojha et al.: Frozen CLIP Features for Universal Fake Image Detection

Owner: **Person 4**. Paper: Ojha, Li, Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023), <https://arxiv.org/abs/2302.10174>. Reference code: <https://github.com/Yuheng-Li/UniversalFakeDetect>.

> **Status note (honesty flag).** The pipeline code, Colab notebook, and commands are complete and smoke-tested on a tiny synthetic dataset (mechanics only). The real experiments on CIFAKE have **not been run yet** in this workspace because there is no local `data/` directory and no CUDA Python environment; results tables below are marked **Pending** with the exact files they come from. No numbers have been filled in by hand. Section references and exact reported numbers from the paper should be double-checked against the PDF before submitting the report (they are reproduced here from our paper notes, not copied from the PDF).

## 1. Review of the paper

### 1.1 The problem: detectors overfit to one generator, and REAL becomes a "sink class"

A classifier trained to tell real from fake images of one generator learns that generator's low-level fingerprint. When it sees an image from an unseen generator, those fingerprints are absent, so the classifier falls back to calling it REAL. The authors call real a **sink class**: it absorbs everything unfamiliar.

In their Table 1, when a trained classifier is tested on diffusion and DALL-E fakes it has never seen, it identifies the real images correctly more than 99% of the time, but catches only about 3–5% of the fakes. This is the failure mode they want to fix: good real recall, almost no fake recall on unseen generators. In our project, Person 1's Wang-style ResNets show the same shape on the extra test set: overall accuracy 62.0% (`resnet50_noaug`) and 60.0% (`resnet50_aug`), with fake recall only about 23–26% (see `report/person1_wang.md` and the `extra_test` results), i.e. unfamiliar Midjourney fakes are mostly sent to the real sink class.

### 1.2 Key idea: do not train a feature space for real-vs-fake

Instead of learning features that separate real from fake on one generator, Ojha et al. reuse **frozen features from a large pre-trained vision-language model, CLIP ViT-L/14** (the last layer of the image encoder; 768 numbers per image). CLIP was trained on a very large, diverse image-text corpus, so its feature space is not tied to any single generator. They call this "fine-grained" feature space because the features are high-dimensional and rich enough to capture subtle visual differences.

### 1.3 Two classifiers on the frozen features

1. **Nearest neighbour (k-NN).** Keep a bank of real training embeddings and a bank of fake training embeddings. For a test image, compute its cosine distance to the closest real training image and to the closest fake training image. It is classified FAKE iff the closest fake is closer than the closest real.
2. **Linear probe.** One linear layer plus sigmoid on the frozen features, trained with binary cross-entropy. The paper applies blur/JPEG augmentation before the encoder when training this probe (Sections 6.3–6.4). The paper mentions a "voting pool size" for k-NN without writing the general-k rule explicitly; `k = 1` is the rule above.

Both are extremely cheap to train compared to fine-tuning a CNN, and both run on the same cached feature vectors.

### 1.4 Reported results

Their headline comparison is Table 3: averaged over all test generators (ProGAN training data, 256×256 images, many unseen generators), a trained ResNet-50 baseline gets about **65%** accuracy, nearest neighbour about **82–84%**, and the linear probe about **81%**. Because the paper uses higher-resolution images, GAN training data, and a different evaluation protocol (it reports average precision and accuracy), we should compare the **pattern** with our results rather than the absolute numbers. Section 6.4 also tests the reverse direction (train on diffusion, test on GANs).

### 1.5 Our critique

- **Strengths.** Simple, cheap, and clearly explained; every result reuses one frozen encoder; the sink-class diagnosis is a sharp way to expose the weakness of trained detectors; the method needs no generator-specific training.
- **Limitations.**
  - The method relies on a very large external model (CLIP ViT-L/14) whose pre-training data is not controlled. The paper itself notes that what links GAN fakes and diffusion fakes in the feature space is still an open question; our frozen-feature approach measures the consequence of that without explaining it.
  - ImageNet-supervised ResNet-50 features are expected to fail (the paper's point that pre-training data matters). Our stretch experiment G is meant to check that claim in our setting.
  - A frozen feature space may be robust to unseen generators only while the unseen generator's artifacts remain visible in CLIP features. On 32×32 CIFAKE images upscaled to 224×224, low-level details may be blurred away, which is a stress test of the claim rather than a neutral reproduction.
  - Training the linear probe with augmentation in the paper is not directly possible when features are cached without augmentation; our probe is trained on clean features only.
  - The paper's generators are mostly GANs from ProGAN; our CIFAKE is diffusion (Stable Diffusion v1.4) and our extra test set is Midjourney. This changes the train→test gap in both directions.

## 2. Our implementation

### 2.1 Pipeline

```
splits/*.csv ──> CLIP image encoder (frozen, upscales 32×32 → 224×224)
                      │  L2-normalised 768-d features (cached once per split)
                      ├──> clip_linear : logistic regression (L2)  ──┐
                      └──> clip_knn    : nearest real vs fake bank ──┴──> clip/predict.py ──> common/evaluate.py
```

The cost is almost entirely in the embedding step; both classifiers then run on cached `.npy` vectors in seconds.

### 2.2 Embedding details

- Backbone: `open_clip` **ViT-L/14** with `pretrained="openai"` (the paper's encoder), fp16 on GPU (`clip/embed.py`). Fallback if needed: ViT-B-32 (512-d), chosen only if the 500-image benchmark shows the train extraction would take far longer than about 1 hour.
- Preprocessing is open_clip's evaluation transform: bicubic resize to 224, centre crop, ImageNet/CLIP normalisation. The 32×32 inputs are therefore upscaled to 224×224. (Note: open_clip prints a harmless `QuickGELU mismatch` warning for the `openai` tag; this is the standard open_clip/timm loading path for these weights. If features look broken, check this first.)
- One shared function, `embed.embed_pil_images`, is used by both extraction and `predict.py`, so cached features and demo/evaluation features are identical by construction.
- Each cache stores: `clip_emb_<tag>_<name>.npy` (float32, L2-normalised), `_paths.csv` (`path,label`, same row order), `_meta.json`. `clip/verify_cache.py` checks row-by-row alignment with the split CSV before fitting.

### 2.3 Classifiers

- **`clip_linear`** (`clip/fit_linear.py`): `scikit-learn` `LogisticRegression(solver="lbfgs")` on L2-normalised features, `P(FAKE) = sigmoid(w·f + b)`. Regularisation strength `C` is chosen from `{0.01, 0.1, 1, 10}` by validation ROC-AUC on `splits/val.csv` only (tie-break: val accuracy). Threshold 0.5. Saved as `models/clip_linear.joblib` (model card dict with weights, `C`, sweep, val metrics).
- **`clip_knn`** (`clip/fit_knn.py`, `clip/knn.py`): `k = 1` is the paper's rule. `P(FAKE) = sigmoid(20 · (max_sim_fake − max_sim_real))`; since sigmoid is monotone, the 0.5 threshold is exactly "fake iff the closest fake is closer than the closest real". `tau = 20` only changes confidence, not accuracy or ROC-AUC. Saved as `models/clip_knn.joblib`.
- **`k > 1` ablation:** majority vote among the `k` nearest training images overall; the returned probability is the FAKE vote fraction. Odd `k` avoids ties at 0.5. Selection of `k` uses val accuracy only.
- **Shared interface** (`clip/predict.py`): `load_model(path)` reads the model card, loads the same CLIP encoder, and returns the classifier; `predict_batch` embeds the PIL images and applies the classifier. `common/evaluate.py` only passes `--model-path`, so the card's `type` field (`linear` / `knn`) decides which classifier is built. `load_model(None)` defaults to the linear probe. The model paths match `common/run_all.py`'s defaults (`models/clip_linear.joblib`, `models/clip_knn.joblib`).

### 2.4 Settings and reproducibility

- Seed 42 everywhere (stratified subsets, sklearn `random_state`).
- Nothing is trained or tuned on `splits/test.csv`, `splits/extra_test.csv`, or distorted splits.
- `scikit-learn` version compatibility handled (`C` vs. new `alpha` parameter in 1.10).
- Training split: full `splits/train.csv` (90,000) if extraction < ~1 h per AGENTS.md, otherwise a stratified 50,000 subset (seed 42), recorded in the report.

### 2.5 Deviations from the paper (state these in the final report)

| # | Paper | Our project |
|---|---|---|
| 1 | Trains on ProGAN/LSUN, 720k images, 256×256 | Trains on CIFAKE: Stable Diffusion v1.4 fakes vs CIFAR-10 real, 32×32 |
| 2 | Native 256×256 images, CLIP input 224×224 | 32×32 images upscaled to 224×224 by open_clip; low-level details may be lost |
| 3 | Linear probe trained with blur/JPEG augmentation before the encoder | Cached clean features only, so no augmentation during probe training |
| 4 | k-NN "voting pool size" mentioned, exact rule for k>1 not specified | k=1 is the paper's closest-real-vs-closest-fake rule; k>1 = majority vote among k nearest overall (our interpretation) |
| 5 | ViT-L/14 | ViT-L/14 if runtime allows, else ViT-B/32 — fill in after running |
| 6 | Reports average precision and accuracy | Shared script reports accuracy/ROC-AUC; AP derived from the same prediction CSVs by `clip/summarize_results.py` |
| 7 | Train GAN → test diffusion | Train diffusion (CIFAKE) → test Midjourney 32×32 (`extra_test`); diffusion→diffusion, easier than the paper's cross-family test |

## 3. Experiments and results (to fill after running)

> Everything below is **Pending**. Run `clip/colab_clip.ipynb` (or the commands in `clip/README.md`), copy the resulting `results/clip_*` and `figures/clip_*` into the repo, and replace each "Pending" with values read from those files. Do not type numbers by hand.

### 3.1 A — In-domain and extra-test performance (must)

Source: `results/clip_linear__*.json`, `results/clip_knn__*.json`, `results/metrics_extended.csv`.

| Method | `cifake_test` acc | `cifake_test` ROC-AUC | `extra_test` acc | `extra_test` ROC-AUC | `extra_test` AP |
|---|---|---|---|---|---|
| `clip_linear` | Pending | Pending | Pending | Pending | Pending |
| `clip_knn` | Pending | Pending | Pending | Pending | Pending |

### 3.2 B & C — Generalization and the sink-class claim (must)

Compare with Person 1's results on the same `extra_test` set (`results/summary.csv`): `resnet50_noaug` 62.0%, `resnet50_aug` 60.0% accuracy. Source for REAL/FAKE split: `results/metrics_extended.csv` (`real_accuracy` = recall on REAL, `fake_accuracy` = recall on FAKE) and `figures/clip_real_vs_fake_extra.png`.

| Method | `extra_test` REAL acc | `extra_test` FAKE acc | Evidence of sink class? |
|---|---|---|---|
| `resnet50_noaug` | Pending (fill from `results/metrics_extended.csv`) | Pending | Pending |
| `resnet50_aug` | Pending | Pending | Pending |
| `clip_linear` | Pending | Pending | Pending |
| `clip_knn` | Pending | Pending | Pending |

### 3.3 A (ablation) — k sweep (should)

Source: `results/clip_knn_k_sweep.csv`, `figures/clip_knn_k_sweep.png`. k chosen on val only (column `chosen_on_val`).

| k | val acc | `cifake_test` acc | `extra_test` acc |
|---|---|---|---|
| 1 (paper rule) | Pending | Pending | Pending |
| 3 | Pending | Pending | Pending |
| 5 | Pending | Pending | Pending |
| 9 | Pending | Pending | Pending |

### 3.4 D — Training-set size (should)

Source: `results/clip_train_size_sweep.csv`, `figures/clip_data_size.png`. Stratified subsets of `train.csv` (seed 42); both classifiers refitted.

| Train images | `clip_linear` val / test / extra acc | `clip_knn` val / test / extra acc |
|---|---|---|
| 1,000 | Pending | Pending |
| 5,000 | Pending | Pending |
| 20,000 | Pending | Pending |
| full (90,000) | Pending | Pending |

### 3.5 E — Robustness to JPEG and blur (should)

Source: `results/clip_linear__jpeg_q*.json`, `results/clip_linear__blur_s*.json` (same for `clip_knn`), and `figures/robustness_plot.png` after rerunning `common/run_all.py` and `common/plot_results.py`.

| Method | clean | q90 | q70 | q50 | s0.5 | s1.0 | s1.5 |
|---|---|---|---|---|---|---|---|
| `clip_linear` | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| `clip_knn` | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

Note: the six distorted splits total ~120k images, so their extraction is as expensive as `train`. If time is short, agree with Person 1 on one fixed subset size shared by all methods and say so.

### 3.6 F — Failure analysis (should)

Sources: `figures/clip_failures.png` (most confident mistakes of `clip_linear` on `extra_test`), `results/clip_failures_clip_linear_extra_test.csv`, `figures/clip_fake_bank_extremes.png`, `results/clip_fake_bank_scores_extra_test.csv`.

Pending. Once available, describe 8–10 misclassified images by what is visible (texture, background, object size — CIFAKE/extra-test filenames do not encode the CIFAR-10/100 class; `splits/extra_test_sources.csv` gives the CIFAR-100 class for real images). For the bank-distance analysis, report whether `extra_test` fakes closer to the fake bank look less realistic, as the paper observes.

### 3.7 G — ImageNet ResNet-50 features instead of CLIP (stretch)

Not implemented yet. If time allows, extract penultimate-layer features from ImageNet ResNet-50 with the same splits and rerun the same classifiers; the claim to test is that pre-training data matters and ImageNet features do not work nearly as well. State clearly as future work if skipped.

## 4. Draft rows for `report/claims_vs_results.md` (Person 1's table)

Verdicts below must be filled only after the results exist; the rule is "reproduced" if the measured pattern matches the claim, "partly reproduced" if it matches only in-domain or only for one classifier, "not reproduced" otherwise.

| Claim from Ojha et al. | What we measure | Measured result | Verdict |
|---|---|---|---|
| Frozen CLIP features generalize better to unseen generators than a trained ResNet-50 | `clip_linear` / `clip_knn` vs `resnet50_noaug` / `resnet50_aug` accuracy on `extra_test` | Pending | Pending |
| Trained classifiers turn unseen fakes into a "sink class" | REAL accuracy vs FAKE accuracy on `extra_test` (confusion matrix) | Pending | Pending |
| Linear probe and k-NN both work in-domain | `cifake_test` accuracy of both vs 50% random baseline | Pending | Pending |
| Nearest-neighbour and linear probe are close (Table 3: 82–84% vs ~81%) | difference between `clip_knn` and `clip_linear` on `cifake_test` and `extra_test` | Pending | Pending |
| Result is not sensitive to k (voting pool) | k sweep on val / test | Pending | Pending |
| Data can be cut 3–4× without a large loss | train-size sweep 1k/5k/20k/full | Pending | Pending |
| Robust under blur and JPEG | distorted test splits | Pending | Pending |
| Pre-training data matters (ImageNet features do not work) | experiment G | Not run (stretch) | Pending |

## 5. Reproduction

```bash
pip install -r requirements.txt
pip install open_clip_torch        # not yet in requirements.txt (Person 5 owns that file)
# then follow clip/colab_clip.ipynb, or the commands in clip/README.md:
# 1) benchmark 500 images -> pick ViT-L-14 vs ViT-B-32 and full vs 50k train
# 2) extract extra_test, val, test, train (+ distorted sets)
# 3) python clip/verify_cache.py --model ViT-L-14
# 4) python clip/fit_linear.py --model ViT-L-14
# 5) python clip/fit_knn.py --model ViT-L-14
# 6) python clip/run_ablations.py --model ViT-L-14
# 7) evaluate both methods on every split with common/evaluate.py
# 8) python common/run_all.py --skip-existing && python common/plot_results.py
# 9) python clip/summarize_results.py
# 10) python clip/failure_analysis.py --method clip_linear --dataset extra_test --k 10
```

## 6. Files

Code (this branch): `clip/embed.py`, `clip/clip_utils.py`, `clip/extract_embeddings.py`, `clip/knn.py`, `clip/fit_linear.py`, `clip/fit_knn.py`, `clip/predict.py`, `clip/run_ablations.py`, `clip/summarize_results.py`, `clip/failure_analysis.py`, `clip/verify_cache.py`, `clip/colab_clip.ipynb`, `clip/README.md`, and this report.

Generated at run time (not committed to git): `models/clip_emb_*.npy` (+ `_paths.csv`, `_meta.json`), `models/clip_linear.joblib`, `models/clip_knn.joblib` (share via Drive); committed: `results/clip_linear__*.json`, `results/clip_knn__*.json`, `results/metrics_extended.csv`, `results/clip_knn_k_sweep.csv`, `results/clip_train_size_sweep.csv`, `results/clip_failures_*.csv`, `results/clip_fake_bank_scores_*.csv`, `figures/clip_real_vs_fake_extra.png`, `figures/clip_failures.png`, `figures/clip_fake_bank_extremes.png`, `figures/clip_knn_k_sweep.png`, `figures/clip_data_size.png`, plus `figures/robustness_plot.png` and `figures/speed_vs_accuracy.png` after rerunning `common/plot_results.py`.

Team follow-ups: Person 5 should add `open_clip_torch` to `requirements.txt` and update the project README; Person 4's rows in `report/claims_vs_results.md` should be filled after the Colab run.
