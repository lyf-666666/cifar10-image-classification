import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models import build_model


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 图像分类训练")
    parser.add_argument("--model", choices=["baseline", "improved"], required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loaders(args):
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])
    if args.model == "improved":
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_transform = val_transform

    train_augmented = datasets.CIFAR10(
        root=args.data_dir, train=True, transform=train_transform, download=True
    )
    train_plain = datasets.CIFAR10(
        root=args.data_dir, train=True, transform=val_transform, download=False
    )

    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(train_plain), generator=generator).tolist()
    train_indices = indices[:45000]
    val_indices = indices[45000:]
    train_set = Subset(train_augmented, train_indices)
    val_set = Subset(train_plain, val_indices)

    loader_generator = torch.Generator().manual_seed(args.seed)
    common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=loader_generator,
        **common,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size * 2, shuffle=False, **common
    )
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_images = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_images += batch_size

    return total_loss / total_images, total_correct / total_images


@torch.inference_mode()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_images = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_images += batch_size

    return total_loss / total_images, total_correct / total_images


def save_curves(history, model_name, results_dir):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title=f"{model_name}: Loss")
    axes[1].plot(epochs, [row["train_acc"] for row in history], label="Train")
    axes[1].plot(epochs, [row["val_acc"] for row in history], label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title=f"{model_name}: Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(results_dir / f"{model_name}_curves.png", dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}", flush=True)
    if device.type == "cuda":
        print(f"显卡: {torch.cuda.get_device_name(0)}", flush=True)

    train_loader, val_loader = build_loaders(args)
    model = build_model(args.model).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {parameter_count:,}", flush=True)

    smoothing = 0.1 if args.model == "improved" else 0.0
    criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history = []
    best_val_acc = 0.0
    best_epoch = 0
    stale_epochs = 0
    start_time = time.perf_counter()
    checkpoint_path = args.checkpoint_dir / f"{args.model}_best.pt"

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seconds": time.perf_counter() - epoch_start,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f} | "
            f"lr {current_lr:.5f} | {row['seconds']:.1f}s",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_name": args.model,
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1

        with open(
            args.results_dir / f"{args.model}_history.json", "w", encoding="utf-8"
        ) as file:
            json.dump(history, file, indent=2)

        if stale_epochs >= args.patience:
            print(f"验证准确率连续 {args.patience} 轮未提升，提前停止。", flush=True)
            break

    training_seconds = time.perf_counter() - start_time
    summary = {
        "model": args.model,
        "seed": args.seed,
        "parameters": parameter_count,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "epochs_ran": len(history),
        "training_seconds": training_seconds,
        "batch_size": args.batch_size,
        "initial_lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": smoothing,
        "optimizer": "SGD(momentum=0.9, nesterov=True)",
        "scheduler": f"CosineAnnealingLR(T_max={args.epochs}, eta_min=1e-5)",
        "early_stopping_patience": args.patience,
        "train_size": 45000,
        "val_size": 5000,
        "test_size": 10000,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }
    with open(
        args.results_dir / f"{args.model}_train_summary.json", "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    save_curves(history, args.model, args.results_dir)
    print(
        f"训练结束：最佳轮次 {best_epoch}，最佳验证准确率 {best_val_acc:.4f}，"
        f"总耗时 {training_seconds / 60:.1f} 分钟。",
        flush=True,
    )


if __name__ == "__main__":
    main()
