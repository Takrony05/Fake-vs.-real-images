# CLIP Fine-Grained Features (`clip/`)

Owner: **Person 4** — Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023).

Frozen CLIP image features + two classifiers trained on CIFAKE:

- `clip_linear`: L2-regularised logistic regression (linear probe) on the frozen features, after a train-fitted whitening transform and with deterministic blur/JPEG augmented training views.
- `clip_knn`: nearest-neighbour comparison on the same cached features (Ojha et al.'s closest-REAL vs. closest-FAKE bank rule, generalised to the mean of the top-`k` similarities per class bank; final card uses `k=13`, `bank_topk`).

Every embedding (cached or live) is produced by `embed.py::embed_pil_images`, so the preprocessing used to build the cache is exactly the preprocessing used by `predict.py` at inference and in the demo. Any train-fitted feature transform is stored inside the joblib model card, so `predict.py` applies it at inference without touching shared code.

## Files

| File | Purpose |
|---|---|
| `embed.py` | Shared frozen CLIP encoder + `embed_pil_images` (L2-normalised float32 features). Default `ViT-L-14` / `openai`; `ViT-B-32` fallback. |
| `clip_utils.py` | Paths, `DATA_DIR` resolution, stratified subsampling (seed 42), cache loading/alignment checks. |
| `extract_embeddings.py` | Extract + cache embeddings for one split; shard saving + resume for Colab; optional `--augment {blur,jpeg,mix}` deterministic training views. |
| `augment.py` | Deterministic per-row blur/JPEG sampler + PIL augmentation used by `extract_embeddings.py`. |
| `feature_transform.py` | Train-fitted feature transforms (`l2`, `l2_center`, `l2_zscore`, `l2_whiten`) stored inside model cards and applied at inference. |
| `knn.py` | Pure-numpy kNN score (`bank_topk` mean top-k similarity per class bank; `k=1` is the paper rule; `vote` is an ablation). |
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

The model cards are large and gitignored. The team's existing Google Drive folder link is:
- **Google Drive folder:** https://drive.google.com/drive/folders/1SXFX6ZzfEHlPYcsHrNGaStke1Wh4NKaa?usp=sharing

Do not assume the Drive copy matches this final run unless Person 4 has uploaded/confirmed it. The final cards in this local run were saved to `models/clip_linear.joblib` and `models/clip_knn.joblib` and are gitignored. They can be rebuilt from the cached embeddings in under a minute on CPU with the exact fit commands in §3 (`fit_linear.py` takes ~2 s for 180k rows; `fit_knn.py` builds the 180k-row bank in ~1 min, 346 MB compressed). Configurations:
- Both classifiers use `ViT-B-32` / `openai` (512-d, fp32) trained on the full 90,000-image `splits/train.csv` plus 90,000 deterministic blur/JPEG augmented views (`train_aug`, `seed=42`), with all hyperparameters selected on `splits/val.csv` only:
  - `clip_linear`: feature transform `l2_whiten` (eps `1e-3`), augmented-row weight `0.25`, `C=10`.
  - `clip_knn`: feature transform `l2_whiten` (eps `3e-4`), 180,000-image bank, `score_rule=bank_topk`, `k=13`.
- The earlier clean-only baseline results are archived in `results/clip_baseline_summary.csv` and `results/clip_baseline_metrics_extended.csv`; the old clean-only `clip_knn_k1.joblib` is only needed for the archived k=1 analysis, not for the report's final figures.

## Data and cache names

Paths in split CSVs are relative to `DATA_DIR` (env var, default `./data`). Cache files for model tag `<tag>` (`vit_l14` for `ViT-L-14`, `vit_b32` for `ViT-B-32`):

```
models/clip_emb_<tag>_<name>.npy        float32 (N, 768), L2-normalised
models/clip_emb_<tag>_<name>_paths.csv  path,label in the same row order
models/clip_emb_<tag>_<name>_meta.json  model, dim, counts, throughput
```

`<name>` is `train`, `train_aug` (optional deterministic augmented training views), `val`, `test`, `extra_test`, `jpeg_q90`, ..., `blur_s1.5`.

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

Final run also extracted deterministic blur/JPEG training views for the probe/kNN bank (same 90k rows and labels as `train.csv`; rows 0..44999/45000..89999 sampled from `(seed=42, row_index)`):

```bash
python clip/extract_embeddings.py --name train_aug --csv splits/train.csv --augment mix --batch-size 128
```

The augmentation is a 50/50 mix of Gaussian blur radius Uniform[0.4, 1.5] and JPEG quality integer Uniform[40, 90] applied before the frozen encoder; no test split is ever augmented into training.

### 2. Verify the cache before using it

```bash
python clip/verify_cache.py --model ViT-L-14
```

Must show `aligned=exact` for every full split you use to train/report.

### 3. Fit classifiers

```bash
# Linear probe, C chosen on val (Cs 0.01..100) -> models/clip_linear.joblib (final config below)
python clip/fit_linear.py --model ViT-B-32 --augment-name train_aug --aug-weight 0.25 \
    --feature-transform l2_whiten --whiten-eps 0.001 --Cs 0.01,0.1,1,10,100 \
    --metrics-out results/clip_linear_fit.json

# kNN final card: 180k bank (clean + train_aug), whitened features, top-13 per-bank similarity
python clip/fit_knn.py --model ViT-B-32 --augment-name train_aug \
    --feature-transform l2_whiten --whiten-eps 0.0003 --k 13 --score-rule bank_topk \
    --metrics-out results/clip_knn_fit.json

# Baseline paper-rule variants still work (clean cache, no transform):
python clip/fit_linear.py --model ViT-L-14
python clip/fit_knn.py --model ViT-L-14 --k 1
```

Optional ablations on cached features (no CLIP re-encoding; a few minutes on CPU):

```bash
python clip/run_ablations.py --model ViT-B-32 \
    --augment-name train_aug --aug-weight 0.25 \
    --feature-transform l2_whiten --whiten-eps 0.0003 \
    --ks 1,5,9,13,15 --score-rule bank_topk
# -> results/clip_knn_k_sweep.csv, results/clip_train_size_sweep.csv,
#    figures/clip_knn_k_sweep.png, figures/clip_data_size.png
```

For the ablation sweep, `k` and `C` are selected on val only. The checked-in `results/clip_knn_k_sweep.csv`, `results/clip_train_size_sweep.csv`, `figures/clip_knn_k_sweep.png` and `figures/clip_data_size.png` were regenerated with the final setup above (`train_aug` bank, `l2_whiten`, `bank_topk`, `ks 1..15`, val picks `k=13`). The size sweep shares the single whitening eps = 3e-4 and picks `C` per size on val (`C=1` at 1k/5k, `C=10` at 20k, `C=100` at full); therefore its full-size linear row differs by ≤0.3 pp from the final `clip_linear` card (eps=1e-3, C=10). The earlier majority-vote ablation is no longer the default; `--score-rule vote` remains only for reproducing that old clean-only baseline.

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
python clip/verify_cache.py --model ViT-B-32
python clip/summarize_results.py  # -> results/metrics_extended.csv, figures/clip_real_vs_fake_extra.png
python clip/failure_analysis.py --method clip_linear --dataset extra_test --k 10 --knn-model models/clip_knn.joblib
python clip/failure_analysis.py --method clip_knn --dataset extra_test --k 10 --no-bank --out figures/clip_failures_knn.png
# -> figures/clip_failures.png, results/clip_failures_clip_linear_extra_test.csv,
#    results/clip_fake_bank_scores_extra_test.csv, figures/clip_fake_bank_extremes.png
```

Note: `common/run_all.py` already expects `models/clip_linear.joblib` and `models/clip_knn.joblib` (no changes needed in `common/`). `common/evaluate.py` loads `clip/predict.py` by file path, so the local `clip/` folder does not clash with any installed `clip` package.

Model weights/banks are large (~346 MB compressed for the final 180k kNN bank) and gitignored; download them from the [Google Drive folder](#saved-models--cached-embeddings-google-drive) above into `models/` (or rebuild with the fit commands; classifier fitting takes seconds for the linear probe and under a minute for the 180k kNN bank on CPU).

## Behaviour of the two classifiers

- **Linear probe** (`clip_linear`): first apply the train-fitted transform stored in the card (final: `l2_whiten`, eps `1e-3`), then `P(FAKE) = sigmoid(w · f' + b)`; `w, b` are fitted with `LogisticRegression(solver="lbfgs")` on clean embeddings plus augmented views weighted `0.25` relative to clean rows. `C` is chosen on `splits/val.csv` by validation ROC-AUC (tie-break accuracy); threshold 0.5.
- **kNN** (`clip_knn`): apply the card's feature transform (final: `l2_whiten`, eps `3e-4`) to query and training embeddings. `bank_topk` compares `mean_topk(sim_fake)` with `mean_topk(sim_real)` per class bank; `k=1` is exactly Ojha et al.'s "closest fake closer than closest real" rule. Score `P(FAKE) = sigmoid(tau * (sim_fake_mean - sim_real_mean))` with `tau=20` only affecting confidence, not accuracy/ROC-AUC. Final card: 180,000-image bank (90k clean + 90k augmented), `k=13`.
- **kNN `vote` ablation**: majority vote among the `k` nearest training images overall; the probability is the fraction of FAKE neighbours (used for the earlier clean-only k-sweep).

## Deviations from the paper (state these in the report)

1. **Training data:** the paper trains on ProGAN/LSUN (720k images, 256×256); we train on CIFAKE (Stable Diffusion v1.4 fakes vs CIFAR-10 real, 32×32).
2. **Upscaling:** CLIP needs 224×224, so 32×32 images are upscaled by open_clip's transform. Low-level details may be blurred away.
3. **Augmentation for the linear probe / kNN bank:** the paper applies blur/JPEG before the encoder when training its linear probe. We now do this too via a cached `<model>_train_aug` view (deterministic 50/50 blur radius U[0.4,1.5] / JPEG quality U{40..90}; `--augment mix`); our deviation is that the augmented views are cached once and the final probe weights them at 0.25 per row relative to clean rows (selected on val), whereas the paper likely regenerates augmentation on the fly with equal weight. Final kNN builds its bank from clean + augmented views.
4. **`k > 1`:** the paper mentions a voting pool size without specifying the general rule. Our final kNN card uses `bank_topk`: mean top-`k` similarity to the REAL bank vs. the FAKE bank (`k=13` selected on val); the earlier ablation used majority vote among the k nearest overall.
5. **Model / data size:** final run uses ViT-B-32 (4 GB GTX 1650; ViT-L-14 was ~17× slower) and the full 90k train split plus 90k augmented views; see `report/person4_ojha.md` deviations table.
6. **Metric:** the paper reports average precision and accuracy; `common/evaluate.py` reports ROC-AUC, so `clip/summarize_results.py` derives average precision from the saved prediction CSVs without editing `common/`.
7. **Extra test set:** `splits/extra_test.csv` has 100 CIFAR-100 real images and 100 Midjourney (diffusion) fake images at 32×32, i.e. diffusion→diffusion, which is easier than the paper's GAN→diffusion test.

## Speed notes

- Embedding is the expensive step: one CLIP forward pass per image (at 224×224). On a Colab T4, ViT-L/14 fp16 typically processes a few hundred images/s, so the ~90k train split takes well under an hour; measure with the 500-image benchmark cell and write down the chosen size.
- Classifier training/scores on cached features take seconds for the linear probe and seconds–minutes for kNN on CPU (numpy matmul).
- `predict.py` measures the honest end-to-end inference time (CLIP encode + classifier) because `common/evaluate.py` times `predict_batch`. Speed-vs-accuracy will show CLIP features are slower per image than a small CNN but need almost no training.
- On a small GPU (4 GB), pass a smaller `--batch-size` to `common/evaluate.py` (for example 16) so ViT-L/14 fp16 fits in memory.
