# Handcrafted features: HOG + LBP + DCT (`handcrafted/`)

Owner: **Person 2**. Paper: *Handcrafted Feature Fusion for Reliable Detection of AI-Generated Images* (arXiv 2601.19262).

Methods: `handcrafted_lgbm` (LightGBM) and `handcrafted_svm` (linear SVM). Both output P(FAKE); label threshold is 0.5.

## Files

| File | What it does |
|---|---|
| `hc_features.py` | HOG, LBP and DCT feature extraction (`FeatureConfig`, `extract_features`, multiprocessing helper) |
| `prototype.py` | Step 1 sanity check on ~500 train images (shapes, ranges, NaNs) |
| `extract.py` | Extracts and caches train/val features to `models/handcrafted_features_*.npy` (timings copied to `results/handcrafted_extraction_timing.json`) |
| `train.py` | Trains LightGBM and linear SVM on cached train features, tunes on val only |
| `predict.py` | Shared interface: `load_model`, `predict`, `predict_batch` |
| `param_study.py` | Step 5 parameter study on val, writes `results/handcrafted_params.csv` and `figures/handcrafted_params.png` |
| `requirements.txt` | Extra packages (`lightgbm`, `scikit-image`, `joblib`) on top of the root `requirements.txt` |

## Features (per 32x32 image, no resizing)

| Group | Setting | Length |
|---|---|---|
| HOG | grayscale, 9 orientations, 8x8-pixel cells, 2x2-cell blocks, L2-Hys | 324 |
| LBP | uniform, P=8, R=1, normalized histogram | 10 |
| DCT | 2D DCT-II (orthonormal) per RGB channel, top-left 8x8 coefficients | 192 |
| **Total** | | **526** |

`extract.py` also caches HOG with 4x4 cells (1,764 values) for the parameter study.

## Classifiers

- **LightGBM:** learning rate 0.05, up to 1000 trees, early stopping on val, `num_leaves` in {31, 63, 127} chosen by val accuracy, seed 42.
- **Linear SVM:** `StandardScaler` + `LinearSVC` (no kernel), `C` in {0.001, 0.01, 0.1, 1} chosen by val accuracy. Probabilities from sigmoid (Platt) calibration, 3-fold CV on the train split.

Final models are fitted on `splits/train.csv` only. Test sets are never used for training or tuning.

## Commands (PowerShell or bash, from the repo root)

```bash
pip install -r requirements.txt -r handcrafted/requirements.txt

# Step 1: sanity check on 500 train images
python handcrafted/prototype.py --n 500

# Step 2: extract + cache train/val features (all CPU cores, ~2-4 min on a 12-core laptop)
python handcrafted/extract.py
#   quick prototype instead: python handcrafted/extract.py --max-samples 5000
#   (refuses to replace an existing full-size cache unless you add --overwrite)

# Step 3: train both models (~10-15 min on the laptop), writes models/*.joblib and results/handcrafted_training.json
python handcrafted/train.py
#   quick prototype instead: python handcrafted/train.py --max-train 5000

# Step 4: evaluate on all 8 test sets with the shared script
python common/evaluate.py --method handcrafted_lgbm --split splits/test.csv --model-path models/handcrafted_lgbm.joblib
python common/evaluate.py --method handcrafted_svm  --split splits/test.csv --model-path models/handcrafted_svm.joblib
#   repeat with splits/extra_test.csv, splits/jpeg_q90.csv, splits/jpeg_q70.csv, splits/jpeg_q50.csv,
#   splits/blur_s0.5.csv, splits/blur_s1.0.csv, splits/blur_s1.5.csv

# Step 5: parameter study on val (HOG cell 8/4 x LBP on/off x DCT on/off, 30k train subset, ~30 min)
#   writes results/handcrafted_params.csv and figures/handcrafted_params.png
python handcrafted/param_study.py
#   full train split instead: python handcrafted/param_study.py --max-train 0
```

Set `DATA_DIR` if the data is not in `./data`. Models are saved in `models/` (gitignored); share them via Drive.

## Trained models (Google Drive)

The trained models are not in git (`models/` is gitignored). Download them into `models/`:

- **Google Drive folder:** https://drive.google.com/drive/folders/15Qr57BtozORWQoPxQCoDF-jivLAkC5od?usp=sharing
- `models/handcrafted_lgbm.joblib` (11 MB), the default for `load_model(None)`
- `models/handcrafted_svm.joblib` (28 KB)

The cached feature files (`models/handcrafted_features_*.npy`, about 0.9 GB) are only needed to retrain; `python handcrafted/extract.py` rebuilds them.

## Using the model from Python

```python
from PIL import Image
from handcrafted.predict import load_model, predict

model = load_model("models/handcrafted_lgbm.joblib")  # or models/handcrafted_svm.joblib
p_fake = predict(model, Image.open("some_image.jpg"))
label = "FAKE" if p_fake >= 0.5 else "REAL"
```

`load_model(None)` loads the LightGBM model. Any image size or mode works: images are converted to RGB and resized to 32x32 first.

## Deviations from the paper

- The paper's best model also uses raw pixels, colour histograms, GLCM and wavelet features. Our brief uses HOG + LBP + DCT only.
- The paper uses a 16-bin LBP histogram; uniform LBP with P=8 has only 10 codes, so we use 10 bins.
- The paper trains on 50,000 CIFAKE images and tunes its threshold on val to maximise F1. We train on the full 90,000-image train split and keep the project-wide 0.5 threshold.
- The paper does not use an SVM; the linear SVM is required by our project brief.
