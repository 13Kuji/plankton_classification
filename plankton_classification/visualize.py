"""Иллюстрации предобработки, аугментаций и примеров классов."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import CLASSES, DATA_DIR, FIGURES_DIR, SEED
from data import letterbox, list_class_images, prepare_image


def save_class_examples(out_path: Path | None = None) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = out_path or FIGURES_DIR / "class_examples.png"
    fig, axes = plt.subplots(3, 3, figsize=(9, 7.2))
    rng = random.Random(SEED)
    for ax, class_name in zip(axes.ravel(), CLASSES):
        files = list_class_images(class_name)
        path = rng.choice(files)
        image = letterbox(Image.open(path).convert("RGB"))
        ax.imshow(image)
        ax.set_title(class_name, fontsize=9)
        ax.axis("off")
    fig.suptitle("Примеры классов после letterbox 224×224")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def save_preprocess_demo(out_path: Path | None = None) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = out_path or FIGURES_DIR / "preprocess_demo.png"
    path = list_class_images("Rhizosolenia")[10]
    original = Image.open(path).convert("RGB")
    boxed = letterbox(original)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    axes[0].imshow(original)
    axes[0].set_title(f"Исходное {original.size[0]}×{original.size[1]}")
    axes[0].axis("off")
    axes[1].imshow(boxed)
    axes[1].set_title("Letterbox 224×224, RGB")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def save_aug_demo(out_path: Path | None = None) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = out_path or FIGURES_DIR / "aug_demo.png"
    path = list_class_images("Chaetoceros")[5]
    original = Image.open(path).convert("RGB")
    rng = random.Random(SEED)
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 5.0))
    axes[0, 0].imshow(letterbox(original))
    axes[0, 0].set_title("Без аугментаций")
    axes[0, 0].axis("off")
    for i, ax in enumerate(axes.ravel()[1:], start=1):
        aug = prepare_image(original, augment=True, rng=rng)
        ax.imshow(aug)
        ax.set_title(f"Аугментация {i}")
        ax.axis("off")
    fig.suptitle("Примеры аугментаций обучающей выборки")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print(save_class_examples())
    print(save_preprocess_demo())
    print(save_aug_demo())
