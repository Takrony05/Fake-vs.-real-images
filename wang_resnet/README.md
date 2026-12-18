# Wang-Style ResNet-50 (`wang_resnet/`)

Owner: **Person 1**

Implements fine-tuned ResNet-50 following Wang et al. (*CNN-generated images are surprisingly easy to spot... for now*, CVPR 2020):
- `resnet50_noaug`: Pretrained ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`) fine-tuned on CIFAKE at `64x64` without blur/JPEG augmentation.
- `resnet50_aug`: Pretrained ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`) fine-tuned on CIFAKE at `64x64` with random Gaussian blur (`p=0.5`, `sigma ~ U[0.1, 2.0]`) and random JPEG compression (`p=0.5`, `quality ~ U[30, 100]`) during training.

**Training hyperparameters (defaults in `train.py`):**
- Optimizer: `AdamW` (`lr=1e-4`, `weight_decay=1e-4`)
- Loss: `BCEWithLogitsLoss`
- Seed: `42`
- Epochs: `3`, Batch size: `64`, Image size: `64x64`

## Pretrained Weights (Google Drive)

Download `resnet50_noaug.pt` and `resnet50_aug.pt` into `models/`:
- **Google Drive folder:** https://drive.google.com/drive/folders/1UM_C8bbuGAd8HFD2O4tEfx2d5k7tw0MQ?usp=sharing
- Trained on 50,000 CIFAKE images for 2 epochs at `64x64` (`--max-train-samples 50000 --epochs 2 --img-size 64 --batch-size 64`).

## 1. Quick Local Prototype (CPU-friendly)

```bash
python wang_resnet/train.py --max-train-samples 5000 --max-val-samples 1000 --epochs 1
```

## 2. Full Training (GPU / Google Colab)

```bash
# Without blur/JPEG augmentation
python wang_resnet/train.py --epochs 3 --img-size 64 --batch-size 64

# With Wang blur/JPEG augmentation
python wang_resnet/train.py --aug --epochs 3 --img-size 64 --batch-size 64
```

Checkpoints are saved every epoch (`models/resnet50_*_epoch<E>.pt`) and the best validation checkpoint is saved to `models/resnet50_noaug.pt` and `models/resnet50_aug.pt`.

For Google Colab, open `wang_resnet/train_colab.ipynb`.

## 3. Evaluate

```bash
python common/evaluate.py --method resnet50_noaug --split splits/test.csv --model-path models/resnet50_noaug.pt
python common/evaluate.py --method resnet50_aug --split splits/test.csv --model-path models/resnet50_aug.pt
```
