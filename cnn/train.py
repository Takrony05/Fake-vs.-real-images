"""Train the CIFAKE CNN using splits/train.csv and splits/val.csv.

Never trains or tunes on splits/test.csv or splits/extra_test.csv.
Saves the best checkpoint (by validation accuracy) to models/cnn.pt and
writes the epoch-by-epoch training history JSON for plotting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cnn.dataset import CifakeSplitDataset, get_data_dir  # noqa: E402
from cnn.model import CifakeCNN, count_parameters, set_seed  # noqa: E402


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Compute average BCE loss and accuracy on a DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def train(args: argparse.Namespace) -> dict[str, object]:
    """Run training loop, save best checkpoint and history JSON."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data_dir = get_data_dir(args.data_dir)

    print(f"Device: {device}")
    print(f"Data dir: {data_dir}")
    print(f"Seed: {args.seed} | Epochs: {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")

    train_ds = CifakeSplitDataset(
        split_csv=args.train_split,
        data_dir=data_dir,
        max_samples=args.max_train_samples,
        seed=args.seed,
        augment=not args.no_flip,
        preload=args.preload,
    )
    val_ds = CifakeSplitDataset(
        split_csv=args.val_split,
        data_dir=data_dir,
        max_samples=args.max_val_samples,
        seed=args.seed,
        augment=False,
        preload=args.preload,
    )
    print(f"Loaded splits -> train: {len(train_ds)}, val: {len(val_ds)}")

    num_workers = 0 if args.preload else args.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = CifakeCNN(dropout=args.dropout).to(device)
    n_params = count_parameters(model)
    print(f"Model: CifakeCNN | Trainable parameters: {n_params:,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = Path(args.history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    history_epochs: list[dict[str, float | int]] = []
    best_val_acc = -1.0
    best_epoch = -1
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * labels.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            running_correct += int((preds == labels).sum().item())
            running_total += int(labels.size(0))
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)
        ep_sec = time.perf_counter() - t_ep

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history_epochs.append(record)

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "train_samples": len(train_ds),
                    "val_samples": len(val_ds),
                    "seed": args.seed,
                    "dropout": args.dropout,
                    "img_size": 32,
                },
                save_path,
            )
            marker = " *saved*"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"{ep_sec:.1f}s{marker}"
        )

        # Save history after every epoch in case of disconnects
        summary = {
            "model": "CifakeCNN",
            "trainable_params": n_params,
            "device": str(device),
            "seed": args.seed,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "augment_hflip": not args.no_flip,
            "epochs_planned": args.epochs,
            "best_epoch": best_epoch,
            "best_val_acc": round(best_val_acc, 6),
            "total_train_time_sec": round(time.perf_counter() - t_start, 2),
            "history": history_epochs,
        }
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(
        f"Training complete in {summary['total_train_time_sec']:.1f}s. "
        f"Best val_acc={best_val_acc:.4f} at epoch {best_epoch}. "
        f"Checkpoint saved to {save_path}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train small CNN on CIFAKE splits.")
    parser.add_argument("--train-split", default=str(REPO_ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-split", default=str(REPO_ROOT / "splits" / "val.csv"))
    parser.add_argument("--data-dir", default=None, help="Override DATA_DIR.")
    parser.add_argument("--save-path", default=str(REPO_ROOT / "models" / "cnn.pt"))
    parser.add_argument("--history-path", default=str(REPO_ROOT / "results" / "cnn_training_history.json"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-flip", action="store_true", help="Disable random horizontal flip.")
    parser.add_argument("--preload", action="store_true", help="Preload images into RAM (faster on CPU).")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
