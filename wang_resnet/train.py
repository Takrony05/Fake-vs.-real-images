"""Train Wang-style ResNet-50 (with and without blur/JPEG augmentation) on CIFAKE."""

from __future__ import annotations

import argparse
import io
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_data_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("DATA_DIR")
    return Path(env_dir) if env_dir else REPO_ROOT / "data"


class WangAugment:
    """Wang et al. (CVPR 2020) training augmentation: random Gaussian blur and JPEG compression."""

    def __init__(self, blur_prob: float = 0.5, jpeg_prob: float = 0.5) -> None:
        self.blur_prob = blur_prob
        self.jpeg_prob = jpeg_prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.blur_prob:
            sigma = random.uniform(0.1, 2.0)
            img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
        if random.random() < self.jpeg_prob:
            quality = random.randint(30, 100)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


class SplitImageDataset(Dataset):
    """Dataset reading relative image paths and labels from a split CSV."""

    def __init__(
        self,
        csv_path: str | Path,
        data_dir: Path,
        transform: transforms.Compose,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        df = pd.read_csv(csv_path)
        if max_samples is not None and max_samples < len(df):
            df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(np.float32).tolist()
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.data_dir / self.paths[idx]
        with Image.open(img_path) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)


def build_resnet50(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def evaluate_val(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def train(args: argparse.Namespace) -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = get_data_dir(args.data_dir)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    run_name = "resnet50_aug" if args.aug else "resnet50_noaug"

    train_steps: list[object] = []
    if args.aug:
        train_steps.append(WangAugment(blur_prob=0.5, jpeg_prob=0.5))
    train_steps.extend(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_transform = transforms.Compose(train_steps)
    val_transform = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = SplitImageDataset(
        args.train_csv, data_dir, train_transform, max_samples=args.max_train_samples
    )
    val_ds = SplitImageDataset(
        args.val_csv, data_dir, val_transform, max_samples=args.max_val_samples
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_resnet50(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    start_epoch = 1
    best_val_acc = -1.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        print(f"Resumed {run_name} from {args.resume} at epoch {start_epoch}")

    print(
        f"Training {run_name} on {device} | train={len(train_ds)} val={len(val_ds)} "
        f"| img_size={args.img_size} | epochs={args.epochs}"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0

        for images, labels in tqdm(train_loader, desc=f"{run_name} epoch {epoch}/{args.epochs}"):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        train_loss = running_loss / max(seen, 1)
        val_loss, val_acc = evaluate_val(model, val_loader, criterion, device)
        elapsed = time.perf_counter() - t0
        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

        ckpt_payload = {
            "epoch": epoch,
            "img_size": args.img_size,
            "aug": args.aug,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "best_val_acc": max(best_val_acc, val_acc),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        epoch_path = models_dir / f"{run_name}_epoch{epoch}.pt"
        torch.save(ckpt_payload, epoch_path)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_path = models_dir / f"{run_name}.pt"
            torch.save(ckpt_payload, best_path)
            print(f"Saved best checkpoint -> {best_path} (val_acc={val_acc:.4f})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-50 on CIFAKE (Wang et al. recipe).")
    parser.add_argument("--aug", action="store_true", help="Enable blur + JPEG training augmentation.")
    parser.add_argument("--train-csv", default=str(REPO_ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-csv", default=str(REPO_ROOT / "splits" / "val.csv"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
