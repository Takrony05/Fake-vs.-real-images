# CLIP Fine-Grained Features (`clip/`)

Owner: **Person 4** — Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023).

Frozen CLIP image features + two classifiers trained on CIFAKE:

- `clip_linear`: L2-regularised logistic regression (linear probe) on the frozen features.
- `clip_knn`: nearest-neighbour comparison (Ojha et al.'s rule: closest REAL vs. closest FAKE training embedding; `k=1`).

Every embedding (cached or live) is produced by `embed.py::embed_pil_images`, so the preprocessing used to build the cache is exactly the preprocessing used by `predict.py` at inference and in the demo.

## Files

| File | Purpose |
|---|---|
| `embed.py` | Shared frozen CLIP encoder + `embed_pil_images` (L2-normalised float32 features). Default `ViT-L-14` / `openai`; `ViT-B-32` fallback. |
| `clip_utils.py` | Paths, `DATA_DIR` resolution, stratified subsampling (seed 42), cache loading/alignment checks. |
| `extract_embeddings.py` | Extract + cache embeddings for one split; shard saving + resume for Colab. |
| `knn.py` | Pure-numpy kNN score (`k=1` paper rule, `k>1` majority vote). |
| `fit_linear.py` | Fit linear probe, tune `C` on `splits/val.csv`, save `models/clip_linear.joblib`. |
| `fit_knn.py` | Build kNN bank card, save `models/clip_knn.joblib`. |
| `predict.py` | Shared interface (`load_model`, `predict`, `predict_batch`). Picks linear vs. kNN from the saved model card (`type` field). |
| `run_ablations.py` | Cached-feature experiments A (k sweep) and D (train-size sweep); writes CSVs + figures. |
| `summarize_results.py` | Adds average precision and REAL/FAKE accuracy from `results/`; builds `figures/clip_real_vs_fake_extra.png`. |
| `failure_analysis.py` | Experiment F: misclassified grid + fakes closest/farthest from the fake bank. |
| `verify_cache.py` | Checks cache shapes, L2 norms, and exact row alignment with `splits/*.csv`. |
| `colab_clip.ipynb` | End-to-end Colab notebook (recommended place to run extraction). |

## Install

The pinned `requirements.txt` does not yet list `open_clip_torch`; install it in addition:

```bash
pip install -r requirements.txt
pip install open_clip_torch
```

Uses the existing pinned versions (PyTorch, scikit-learn, pandas, joblib, tqdm). `scikit-learn` provides `joblib` and `LogisticRegression`.

## Saved Models & Cached Embeddings (Google Drive)

Download `clip_linear.joblib`, `clip_knn.joblib`, and `clip_knn_k1.joblib` (plus optional `clip_emb_vit_b32_*` caches) into `models/`:
- **Google Drive folder:** https://drive.google.com/drive/folders/1SXFX6ZzfEHlPYcsHrNGaStke1Wh4NKaa?usp=sharing
- Fitted on the full 90,000-image `splits/train.csv` with `ViT-B-32` / `openai` (512-d, fp32); `clip_linear` uses `C=10` and `clip_knn` uses `k=9` (both selected on `splits/val.csv`).

## Data and cache names

Paths in split CSVs are relative to `DATA_DIR` (env var, default `./data`). Cache files for model tag `<tag>` (`vit_l14` for `ViT-L-14`, `vit_b32` for `ViT-B-32`):

```
models/clip_emb_<tag>_<name>.npy        float32 (N, 768), L2-normalised
models/clip_emb_<tag>_<name>_paths.csv  path,label in the same row order
models/clip_emb_<tag>_<name>_meta.json  model, dim, counts, throughput
```

`<name>` is `train`, `val`, `test`, `extra_test`, `jpeg_q90`, ..., `blur_s1.5`.

## Exact commands

Run from the repo root. Prefix with `python` locally or `!python` in a notebook.

### 1. Extraction (do in this order: small splits first, `train` last)

```bash
# Benchmark: 500 images (stratified subset of val) — gives img/s for model choice
python clip/extract_embeddings.py --name bench_val --csv splits/val.csv --limit 500
# Decision rule (AGENTS.md): full train (~90k) if 90000 / img_per_sec < ~1 hour, else 50k, else ViT-B-32.

# Bench files: delete models/clip_emb_vit_l14_bench_val* when done, then:
python clip/extract_embeddings.py --name extra_test --csv splits/extra_test.csv
python clip/extract_embeddings.py --name val        --csv splits/val.csv
python clip/extract_embeddings.py --name test       --csv splits/test.csv
python clip/extract_embeddings.py --name train      --csv splits/train.csv
```

- Every ~20 batches a shard is written to `models/clip_shards/<tag>_<name>/`. If Colab disconnects, re-run the **same command**; it resumes from the first missing row. When all rows are done the shards are merged and deleted.
- `--overwrite` re-extracts from scratch; `--keep-shards` keeps shard files after finalising.
- `--model ViT-B-32` uses the faster fallback (512-d cache files with tag `vit_b32`). On our local GTX 1650 (4 GB), ViT-B-32 fp32 ran at ~80–115 img/s per split versus ~8.8 img/s for ViT-L-14 fp32, so the reported run uses ViT-B-32 and the full 90k train split (see `report/person4_ojha.md`, deviations).
- CUDA runs use **fp32** by default: fp16 on the GTX 1650 was ~4× slower than fp32 (35 vs 137 img/s for ViT-B-32 in a 500-image benchmark) because the fp16 path did not use tensor cores. Set `CLIP_HALF=1` only on GPUs where fp16 is actually faster (e.g. Colab T4), and use the same setting for extraction and prediction.

Distorted sets (each ~20k images = 120k extra images, ~as costly as `train`); queue last or agree on a fixed shared subset with Person 1:

```bash
for ds in jpeg_q90 jpeg_q70 jpeg_q50 blur_s0.5 blur_s1.0 blur_s1.5; do
  python clip/extract_embeddings.py --name $ds --csv splits/$ds.csv
done
```

### 2. Verify the cache before using it

```bash
python clip/verify_cache.py --model ViT-L-14
```

Must show `aligned=exact` for every full split you use to train/report.

### 3. Fit classifiers

```bash
# Linear probe, C chosen on val (default Cs 0.01,0.1,1,10) -> models/clip_linear.joblib
python clip/fit_linear.py --model ViT-L-14

# kNN, k=1 = paper's closest-real vs closest-fake bank rule -> models/clip_knn.joblib
python clip/fit_knn.py --model ViT-L-14
```

Optional ablations on cached features (no CLIP re-encoding; a few minutes on CPU):

```bash
python clip/run_ablations.py --model ViT-L-14
# -> results/clip_knn_k_sweep.csv, results/clip_train_size_sweep.csv,
#    figures/clip_knn_k_sweep.png, figures/clip_data_size.png
```

If the k sweep picks `k > 1` on val, rebuild the final card with that `k` (and note it). Keep a k=1 copy separately if you want the bank-extremes failure figure, which is defined for the paper's k=1 rule:

```bash
python clip/fit_knn.py --model ViT-L-14 --k <best_k>
python clip/fit_knn.py --model ViT-L-14 --k 1 --out models/clip_knn_k1.joblib
```

### 4. Evaluate with the shared script

`common/evaluate.py` only passes `--model-path`, so the saved model card's `type` selects the classifier:

```bash
python common/evaluate.py --method clip_linear --split splits/test.csv       --model-path models/clip_linear.joblib
python common/evaluate.py --method clip_linear --split splits/extra_test.csv --model-path models/clip_linear.joblib
python common/evaluate.py --method clip_knn    --split splits/test.csv       --model-path models/clip_knn.joblib
python common/evaluate.py --method clip_knn    --split splits/extra_test.csv --model-path models/clip_knn.joblib
# ... same for splits/jpeg_q90.csv, jpeg_q70, jpeg_q50, blur_s0.5, blur_s1.0, blur_s1.5
```

Outputs go to `results/<method>__<dataset>.json` and `results/<method>__<dataset>_preds.csv` (`test.csv` becomes dataset `cifake_test`). Rebuild the shared summary / figures and add AP + per-class accuracy:

```bash
python common/run_all.py          # or --skip-existing if results already exist
python common/plot_results.py
python clip/summarize_results.py  # -> results/metrics_extended.csv, figures/clip_real_vs_fake_extra.png
python clip/failure_analysis.py --method clip_linear --dataset extra_test --k 10 --knn-model models/clip_knn_k1.joblib
# -> figures/clip_failures.png, results/clip_failures_clip_linear_extra_test.csv,
#    results/clip_fake_bank_scores_extra_test.csv, figures/clip_fake_bank_extremes.png
```

Note: `common/run_all.py` already expects `models/clip_linear.joblib` and `models/clip_knn.joblib` (no changes needed in `common/`). `common/evaluate.py` loads `clip/predict.py` by file path, so the local `clip/` folder does not clash with any installed `clip` package.

Model weights/banks are large (~172 MB for each 90k kNN bank) and gitignored; download them from the [Google Drive folder](#saved-models--cached-embeddings-google-drive) above into `models/`.

## Behaviour of the two classifiers

- **Linear probe** (`clip_linear`): `P(FAKE) = sigmoid(w · f + b)` where `f` is the L2-normalised 768-d feature. `w, b` are fitted with `LogisticRegression(solver="lbfgs")`; `C` is chosen on `splits/val.csv` by validation ROC-AUC (tie-break accuracy). Selected by accuracy and ROC-AUC on val; threshold 0.5.
- **kNN** (`clip_knn`, `k=1`): for a query feature `q`, compute `sim_fake = max cosine(q, fake train bank)` and `sim_real = max cosine(q, real train bank)`. Score `P(FAKE) = sigmoid(20 * (sim_fake - sim_real))`. Since sigmoid is monotone, threshold 0.5 is exactly Ojha et al.'s rule "fake iff closest fake is closer than closest real". `tau=20` only affects confidence/calibration, not accuracy or ROC-AUC.
- **kNN k>1 ablation**: majority vote among the `k` nearest training images overall; the probability is the fraction of FAKE neighbours. Odd `k` avoids ties at 0.5.

## Deviations from the paper (state these in the report)

1. **Training data:** the paper trains on ProGAN/LSUN (720k images, 256×256); we train on CIFAKE (Stable Diffusion v1.4 fakes vs CIFAR-10 real, 32×32).
2. **Upscaling:** CLIP needs 224×224, so 32×32 images are upscaled by open_clip's transform. Low-level details may be blurred away.
3. **No augmentation for the linear probe:** the paper applies blur/JPEG to features/images when training its linear probe; with cached features we only train on clean CIFAKE features.
4. **`k > 1`:** the paper mentions a voting pool size without spelling out the exact rule; we use majority vote among the k nearest neighbours overall for k>1.
5. **Model / data size:** note whether ViT-L-14 or ViT-B-32 was finally used, and whether the full 90k train split or a 50k subset was used (per AGENTS.md).
6. **Metric:** the paper reports average precision and accuracy; `common/evaluate.py` reports ROC-AUC, so `clip/summarize_results.py` derives average precision from the saved prediction CSVs without editing `common/`.
7. **Extra test set:** `splits/extra_test.csv` has 100 CIFAR-100 real images and 100 Midjourney (diffusion) fake images at 32×32, i.e. diffusion→diffusion, which is easier than the paper's GAN→diffusion test.

## Speed notes

- Embedding is the expensive step: one CLIP forward pass per image (at 224×224). On a Colab T4, ViT-L/14 fp16 typically processes a few hundred images/s, so the ~90k train split takes well under an hour; measure with the 500-image benchmark cell and write down the chosen size.
- Classifier training/scores on cached features take seconds for the linear probe and seconds–minutes for kNN on CPU (numpy matmul).
- `predict.py` measures the honest end-to-end inference time (CLIP encode + classifier) because `common/evaluate.py` times `predict_batch`. Speed-vs-accuracy will show CLIP features are slower per image than a small CNN but need almost no training.
- On a small GPU (4 GB), pass a smaller `--batch-size` to `common/evaluate.py` (for example 16) so ViT-L/14 fp16 fits in memory.
