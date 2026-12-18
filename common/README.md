# Common Data, Splits, and Evaluation (`common/`)

Owner: **Person 1**

This folder contains the shared data preparation, distortion generator, evaluation script, and `random` baseline used by everyone in the project.

## 1. Setup

```bash
pip install -r requirements.txt
```

Set `DATA_DIR` if your dataset lives outside `./data`:

```bash
# Linux / macOS / Colab
export DATA_DIR=/path/to/data

# PowerShell (Windows)
$env:DATA_DIR="C:\path\to\data"
```

## 2. Download CIFAKE and Create Splits

```bash
python common/prepare_cifake.py
```

If you already downloaded and extracted CIFAKE into `data/cifake/` (containing `train/REAL`, `train/FAKE`, `test/REAL`, `test/FAKE`), run:

```bash
python common/prepare_cifake.py --skip-download
```

This creates:
- `splits/train.csv` (90% of official train, stratified, seed 42)
- `splits/val.csv` (10% of official train, stratified, seed 42)
- `splits/test.csv` (official test split)

Labels: `0 = REAL`, `1 = FAKE`. Paths are relative to `DATA_DIR`.

## 3. Generate Distorted Test Sets

```bash
python common/distortions.py
```

Creates `data/distorted/{jpeg_q90,jpeg_q70,jpeg_q50,blur_s0.5,blur_s1.0,blur_s1.5}/` and corresponding CSVs under `splits/`.

## 4. Evaluate Any Method

```bash
# Random baseline
python common/evaluate.py --method random --split splits/test.csv

# Other methods (examples)
python common/evaluate.py --method resnet50_aug --split splits/test.csv --model-path models/resnet50_aug.pt
python common/evaluate.py --method cnn --split splits/test.csv --model-path models/cnn.pt
python common/evaluate.py --method clip_linear --split splits/test.csv --model-path models/clip_linear.joblib
```

Outputs are written to:
- `results/<method>__<dataset>.json`
- `results/<method>__<dataset>_preds.csv`

Note: `evaluate.py` loads `<method>/predict.py` by file path so a local `clip/` folder never shadows an installed `clip` package. The `random` baseline resets its `np.random.default_rng(42)` generator per dataset in `run_all.py`, so running `evaluate.py --method random --split <csv>` standalone reproduces the exact same numbers.

## 5. Run All Available Methods & Generate Figures

```bash
python common/run_all.py
python common/plot_results.py
python common/verify_data.py
```

## 6. Dummy `predict.py` Template for Teammates

Copy this into `<your_folder>/predict.py` and replace the internals with your model:

```python
from PIL import Image
import numpy as np


def load_model(path: str | None = None):
    """Load weights or a fitted classifier. Return an object used by the functions below."""
    return {"path": path}


def predict(model, image: Image.Image) -> float:
    """Return probability that the image is FAKE, in [0, 1]."""
    return 0.5


def predict_batch(model, images: list[Image.Image]) -> np.ndarray:
    """Return an array of shape (N,) with probabilities of FAKE."""
    return np.full(len(images), 0.5, dtype=np.float64)
```
