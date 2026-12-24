"""Цикл обучения, early stopping и расчёт метрик."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CLASSES, EARLY_STOPPING_PATIENCE, FIGURES_DIR, MAX_EPOCHS
from models import set_resnet_train_mode


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Неизвестный optimizer: {name}")


@torch.no_grad()
def predict_loader(model, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits = []
    all_labels = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    n = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels).numpy()
    preds = logits.argmax(dim=1).numpy()
    return {
        "loss": total_loss / max(n, 1),
        "labels": labels,
        "preds": preds,
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def compute_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(len(CLASSES))), zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES))))
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "precision_macro": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "per_class": {
            CLASSES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(CLASSES))
        },
        "confusion_matrix": cm.tolist(),
    }


def plot_history(history: dict, out_path: Path, title: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Эпоха")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Эпоха")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_confusion(cm: list[list[int]], out_path: Path, title: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def train_one_epoch(model, loader, optimizer, device, resnet_mode: str | None):
    if resnet_mode is None:
        model.train()
    else:
        set_resnet_train_mode(model, resnet_mode)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    n = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def fit_model(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    optimizer,
    device: torch.device,
    run_name: str,
    checkpoint_path: Path,
    resnet_mode: str | None = None,
    max_epochs: int = MAX_EPOCHS,
    patience: int = EARLY_STOPPING_PATIENCE,
) -> dict:
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }
    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], optimizer, device, resnet_mode
        )
        val_stats = predict_loader(model, loaders["val"], device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_stats["loss"])
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_stats["accuracy"])
        history["val_macro_f1"].append(val_stats["macro_f1"])

        print(
            f"[{run_name}] epoch {epoch:02d}/{max_epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_stats['loss']:.4f} "
            f"train_acc={train_acc:.3f} val_acc={val_stats['accuracy']:.3f} "
            f"val_f1={val_stats['macro_f1']:.3f}"
        )

        if val_stats["macro_f1"] > best_f1 + 1e-4:
            best_f1 = val_stats["macro_f1"]
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_macro_f1": best_f1,
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= patience:
                print(f"[{run_name}] early stopping на эпохе {epoch}, best={best_epoch}")
                break

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    return {"history": history, "best_epoch": best_epoch, "best_val_macro_f1": best_f1}


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
