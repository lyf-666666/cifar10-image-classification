import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import build_model


CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 测试与分析")
    parser.add_argument("--model", choices=["baseline", "improved", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    return parser.parse_args()


def denormalize(tensor):
    image = tensor.permute(1, 2, 0).cpu().numpy()
    image = image * CIFAR_STD + CIFAR_MEAN
    return np.clip(image, 0, 1)


@torch.inference_mode()
def get_predictions(model, loader, device):
    model.eval()
    labels_all = []
    predictions_all = []
    probabilities_all = []
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels_device = labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels_device)
        probabilities = torch.softmax(outputs.float(), dim=1)

        total_loss += loss.item() * labels.size(0)
        labels_all.append(labels.numpy())
        predictions_all.append(outputs.argmax(dim=1).cpu().numpy())
        probabilities_all.append(probabilities.cpu().numpy())

    return (
        np.concatenate(labels_all),
        np.concatenate(predictions_all),
        np.concatenate(probabilities_all),
        total_loss / len(loader.dataset),
    )


def save_confusion_matrix(matrix, model_name, results_dir):
    fig, axis = plt.subplots(figsize=(8.2, 7.2))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(10), yticks=np.arange(10),
        xticklabels=CLASSES, yticklabels=CLASSES,
        xlabel="Predicted label", ylabel="True label",
        title=f"{model_name}: Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    threshold = matrix.max() * 0.55
    for row in range(10):
        for col in range(10):
            axis.text(
                col, row, str(matrix[row, col]),
                ha="center", va="center", fontsize=8,
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(results_dir / f"{model_name}_confusion_matrix.png", dpi=190)
    plt.close(fig)


def save_class_accuracy(per_class, model_name, results_dir):
    fig, axis = plt.subplots(figsize=(10, 4.3))
    bars = axis.bar(CLASSES, per_class, color="#4C78A8")
    axis.set(
        ylim=(0, 1.05), ylabel="Accuracy",
        title=f"{model_name}: Per-class Test Accuracy",
    )
    axis.grid(axis="y", alpha=0.25)
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for bar, value in zip(bars, per_class):
        axis.text(
            bar.get_x() + bar.get_width() / 2, value + 0.015,
            f"{value:.3f}", ha="center", va="bottom", fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(results_dir / f"{model_name}_per_class_accuracy.png", dpi=180)
    plt.close(fig)


def save_misclassified(test_set, labels, predictions, probabilities, results_dir):
    errors = np.flatnonzero(predictions != labels)
    confidence = probabilities[errors, predictions[errors]]
    selected = errors[np.argsort(-confidence)[:12]]

    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for axis, index in zip(axes.flat, selected):
        image, _ = test_set[index]
        axis.imshow(denormalize(image))
        axis.set_title(
            f"True: {CLASSES[labels[index]]}\n"
            f"Pred: {CLASSES[predictions[index]]} "
            f"({probabilities[index, predictions[index]]:.2f})",
            fontsize=10,
        )
        axis.axis("off")
    fig.suptitle("High-confidence Misclassified Examples", fontsize=14)
    fig.tight_layout()
    fig.savefig(results_dir / "improved_misclassified.png", dpi=190)
    plt.close(fig)


def save_gradcam(model, test_set, labels, predictions, results_dir, device):
    wanted = [3, 5, 8, 9]  # cat、dog、ship、truck
    selected = []
    for class_id in wanted:
        matches = np.flatnonzero((labels == class_id) & (predictions == class_id))
        selected.append(int(matches[0]))

    images = torch.stack([test_set[index][0] for index in selected]).to(device)
    target_classes = labels[selected]
    activations = {}
    gradients = {}

    def forward_hook(_module, _inputs, output):
        activations["value"] = output.detach()

    def backward_hook(_module, _grad_inputs, grad_output):
        gradients["value"] = grad_output[0].detach()

    target_layer = model.layer4[-1].conv2
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    model.eval()
    model.zero_grad(set_to_none=True)
    outputs = model(images)
    score = outputs[torch.arange(len(selected), device=device), torch.tensor(target_classes, device=device)]
    score.sum().backward()

    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cams = F.relu((weights * activations["value"]).sum(dim=1))
    cams = F.interpolate(
        cams.unsqueeze(1), size=(32, 32), mode="bilinear", align_corners=False
    ).squeeze(1)
    cams = cams.cpu().numpy()
    cams = (cams - cams.min(axis=(1, 2), keepdims=True)) / (
        cams.max(axis=(1, 2), keepdims=True) - cams.min(axis=(1, 2), keepdims=True) + 1e-8
    )

    forward_handle.remove()
    backward_handle.remove()

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for column, index in enumerate(selected):
        original = denormalize(test_set[index][0])
        heatmap = plt.get_cmap("jet")(cams[column])[:, :, :3]
        overlay = np.clip(0.55 * original + 0.45 * heatmap, 0, 1)
        axes[0, column].imshow(original)
        axes[0, column].set_title(CLASSES[labels[index]])
        axes[1, column].imshow(overlay)
        axes[1, column].set_xlabel("Grad-CAM")
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    fig.suptitle("Improved Model: Image Regions Used for Classification", fontsize=14)
    fig.tight_layout()
    fig.savefig(results_dir / "improved_gradcam.png", dpi=200)
    plt.close(fig)


def save_comparison(results_dir):
    histories = {}
    for name in ["baseline", "improved"]:
        with open(results_dir / f"{name}_history.json", encoding="utf-8") as file:
            histories[name] = json.load(file)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, color in [("baseline", "#E45756"), ("improved", "#4C78A8")]:
        history = histories[name]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["val_loss"] for row in history], label=name, color=color)
        axes[1].plot(epochs, [row["val_acc"] for row in history], label=name, color=color)
    axes[0].set(xlabel="Epoch", ylabel="Validation Loss", title="Validation Loss Comparison")
    axes[1].set(xlabel="Epoch", ylabel="Validation Accuracy", title="Validation Accuracy Comparison")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=190)
    plt.close(fig)


def evaluate_one(name, args, test_set, test_loader, device):
    checkpoint_path = args.checkpoint_dir / f"{name}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model(name).to(device)
    model.load_state_dict(checkpoint["model_state"])

    labels, predictions, probabilities, test_loss = get_predictions(model, test_loader, device)
    matrix = np.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
    per_class = matrix.diagonal() / matrix.sum(axis=1)
    metrics = {
        "model": name,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_val_accuracy": float(checkpoint["best_val_acc"]),
        "test_loss": float(test_loss),
        "test_accuracy": float((predictions == labels).mean()),
        "per_class_accuracy": {
            class_name: float(value) for class_name, value in zip(CLASSES, per_class)
        },
        "confusion_matrix": matrix.tolist(),
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }
    with open(args.results_dir / f"{name}_test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    save_confusion_matrix(matrix, name, args.results_dir)
    save_class_accuracy(per_class, name, args.results_dir)
    if name == "improved":
        save_misclassified(test_set, labels, predictions, probabilities, args.results_dir)
        save_gradcam(model, test_set, labels, predictions, args.results_dir, device)

    print(
        f"{name}: test loss={test_loss:.4f}, "
        f"test accuracy={metrics['test_accuracy']:.4f}",
        flush=True,
    )
    return metrics


def main():
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_set = datasets.CIFAR10(
        root=args.data_dir,
        train=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]),
        download=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    names = ["baseline", "improved"] if args.model == "all" else [args.model]
    all_metrics = {}
    for name in names:
        all_metrics[name] = evaluate_one(name, args, test_set, test_loader, device)

    if args.model == "all":
        all_metrics["accuracy_improvement"] = (
            all_metrics["improved"]["test_accuracy"]
            - all_metrics["baseline"]["test_accuracy"]
        )
        with open(args.results_dir / "metrics.json", "w", encoding="utf-8") as file:
            json.dump(all_metrics, file, indent=2, ensure_ascii=False)
        save_comparison(args.results_dir)


if __name__ == "__main__":
    main()
