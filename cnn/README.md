# CIFAKE Small CNN (`cnn/`) — Person 3

Implementation of the small CNN classifier for the `cifake` paper:
Bird & Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images* (IEEE Access 2024, https://arxiv.org/abs/2303.14126).

## Architecture (`cnn/model.py`)

`CifakeCNN` is a compact 3-block convolutional neural network taking `32x32` RGB images normalized to `[-1, 1]` and outputting a single logit representing `P(FAKE)` (label convention: `0 = REAL`, `1 = FAKE`).

- Block 1: `Conv2d(3, 32, 3, padding=1)` -> `BatchNorm2d(32)` -> `ReLU` -> `MaxPool2d(2)` (`32x32 -> 16x16`)
- Block 2: `Conv2d(32, 64, 3, padding=1)` -> `BatchNorm2d(64)` -> `ReLU` -> `MaxPool2d(2)` (`16x16 -> 8x8`)
- Block 3: `Conv2d(64, 128, 3, padding=1)` -> `BatchNorm2d(128)` -> `ReLU` -> `MaxPool2d(2)` (`8x8 -> 4x4`)
- Classifier: `Flatten` -> `Linear(2048, 256)` -> `ReLU` -> `Dropout(0.5)` -> `Linear(256, 1)`

Trainable parameters: **618,497** (saved checkpoint `models/cnn.pt` is ~2.4 MB).

### Grad-CAM target layer (for Person 5)

The last convolutional layer is `net.conv3` (also accessible via `net.get_target_layer()`), which produces feature maps of shape `(B, 128, 8, 8)` before the final max-pool.

```python
from cnn.predict import load_model

bundle = load_model("models/cnn.pt")
model = bundle["net"]
target_layer = model.get_target_layer()  # model.conv3
```

## Shared Interface (`cnn/predict.py`)

Exposes the project-standard functions:
- `load_model(path: str | None = None)` (defaults to `models/cnn.pt`)
- `predict(model, image: Image.Image) -> float`
- `predict_batch(model, images: list[Image.Image]) -> np.ndarray`

## Exact Commands

### 1. Setup

```bash
pip install -r requirements.txt
```

Set `DATA_DIR` if your `data/` directory is outside the repository root:

```bash
# Linux / macOS / Colab
export DATA_DIR=/path/to/data

# PowerShell (Windows)
$env:DATA_DIR="C:\path\to\data"
```

### 2. Quick 5k Prototype

```bash
python cnn/train.py \
  --max-train-samples 5000 \
  --max-val-samples 1000 \
  --epochs 3 \
  --batch-size 128 \
  --preload \
  --save-path models/cnn_proto.pt \
  --history-path results/cnn_proto_history.json
```

### 3. Full Training (90k train / 10k val)

```bash
python cnn/train.py \
  --epochs 12 \
  --batch-size 128 \
  --lr 0.001 \
  --preload \
  --save-path models/cnn.pt \
  --history-path results/cnn_training_history.json
```

Training uses `splits/train.csv` (90,000 images) and selects the best checkpoint by validation accuracy on `splits/val.csv` (10,000 images). `splits/test.csv` and `splits/extra_test.csv` are never used for training or tuning.

### 4. Evaluate on All Datasets

```bash
python common/evaluate.py --method cnn --split splits/test.csv --model-path models/cnn.pt
python common/evaluate.py --method cnn --split splits/extra_test.csv --model-path models/cnn.pt
python common/evaluate.py --method cnn --split splits/jpeg_q90.csv --model-path models/cnn.pt
python common/evaluate.py --method cnn --split splits/jpeg_q70.csv --model-path models/cnn.pt
python common/evaluate.py --method cnn --split splits/jpeg_q50.csv --model-path models/cnn.pt
python common/evaluate.py --method cnn --split splits/blur_s0.5.csv --model-path models/cnn.pt
python common/evaluate.py --method cnn --split splits/blur_s1.0.csv --model-path models/cnn.pt
python common/evaluate.py --method cnn --split splits/blur_s1.5.csv --model-path models/cnn.pt
```

### 5. Regenerate Figures

```bash
python cnn/plot_figures.py
```

Generates:
- `figures/cnn_training.png`
- `figures/cnn_robustness.png`
- `figures/cnn_confusion_matrix.png`

## Google Colab / Kaggle Notes

- Upload or clone the repo, install `requirements.txt`, and run `common/prepare_cifake.py` to download CIFAKE.
- On a GPU runtime, omit `--preload` (or keep it if RAM allows; 90k `32x32` uint8 images use ~276 MB RAM).
- Save `models/cnn.pt` to Drive immediately after training so Person 5 can run Grad-CAM.

## Files in `cnn/`

| File | Purpose |
|---|---|
| `cnn/__init__.py` | Package marker |
| `cnn/model.py` | `CifakeCNN` definition, `set_seed`, `count_parameters` |
| `cnn/dataset.py` | `CifakeSplitDataset` and image preprocessing helpers |
| `cnn/train.py` | Training loop, best-val checkpointing, history JSON export |
| `cnn/predict.py` | Shared `load_model`, `predict`, `predict_batch` interface |
| `cnn/plot_figures.py` | Training curves, robustness comparison, confusion matrices |
| `cnn/README.md` | This file |
