"""Загрузка WHOI-Plankton, разбиение выборок и преобразования изображений."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import (
    ARTIFACTS,
    CLASSES,
    DATA_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
    SPLITS_PATH,
    TEST_PER_CLASS,
    TRAIN_PER_CLASS,
    VAL_PER_CLASS,
)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_class_images(class_name: str) -> list[Path]:
    folder = DATA_DIR / class_name
    files = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    return sorted(files)


def build_splits(force: bool = False) -> dict:
    """Стратифицированное разбиение с фиксированным числом train-изображений."""
    if SPLITS_PATH.exists() and not force:
        with SPLITS_PATH.open() as f:
            return json.load(f)

    rng = np.random.default_rng(SEED)
    splits = {"train": [], "val": [], "test": [], "classes": CLASSES, "seed": SEED}
    counts = {}

    for label, class_name in enumerate(CLASSES):
        files = list_class_images(class_name)
        needed = TRAIN_PER_CLASS + VAL_PER_CLASS + TEST_PER_CLASS
        if len(files) < needed:
            raise RuntimeError(
                f"Класс {class_name}: {len(files)} изображений, нужно минимум {needed}"
            )
        idx = rng.permutation(len(files))
        chosen = [files[i] for i in idx[:needed]]
        train_files = chosen[:TRAIN_PER_CLASS]
        val_files = chosen[TRAIN_PER_CLASS:TRAIN_PER_CLASS + VAL_PER_CLASS]
        test_files = chosen[TRAIN_PER_CLASS + VAL_PER_CLASS:]
        for split_name, subset in (
            ("train", train_files),
            ("val", val_files),
            ("test", test_files),
        ):
            for path in subset:
                splits[split_name].append(
                    {"path": str(path), "label": label, "class_name": class_name}
                )
        counts[class_name] = {
            "available": len(files),
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        }

    splits["counts"] = counts
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with SPLITS_PATH.open("w") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)
    return splits


def border_fill_value(image: Image.Image) -> int:
    """Медиана краевых пикселей — типичный фон IFCB-кадра."""
    gray = image.convert("L")
    arr = np.asarray(gray)
    border = np.concatenate(
        [arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]]
    )
    return int(np.median(border))


def pad_to_square(image: Image.Image) -> Image.Image:
    """Дополнить кадр до квадрата фоном IFCB, не меняя пропорции клетки."""
    image = image.convert("RGB")
    fill = border_fill_value(image)
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (fill, fill, fill))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def letterbox(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    """Сохранить пропорции: квадратный паддинг и resize до size×size."""
    squared = pad_to_square(image)
    return squared.resize((size, size), Image.Resampling.BILINEAR)


def apply_augmentations(image: Image.Image, rng: random.Random) -> Image.Image:
    """Геометрические и фотометрические аугментации на квадратном кадре."""
    image = image.convert("RGB")
    fill = border_fill_value(image)
    rgb_fill = (fill, fill, fill)

    # Ориентация клетки в кадре IFCB произвольна, поэтому допустим полный поворот.
    # Квадратный холст уже содержит клетку целиком, поэтому концы цепочек не срезаются.
    angle = rng.uniform(-180.0, 180.0)
    image = image.rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=rgb_fill,
    )

    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
    if rng.random() < 0.5:
        image = ImageOps.flip(image)

    # Лёгкое масштабирование без кропа диагностических концов.
    scale = rng.uniform(0.95, 1.05)
    if abs(scale - 1.0) > 1e-3:
        w, h = image.size
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        scaled = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (w, h), rgb_fill)
        if scale >= 1.0:
            left = (new_w - w) // 2
            top = (new_h - h) // 2
            image = scaled.crop((left, top, left + w, top + h))
        else:
            canvas.paste(scaled, ((w - new_w) // 2, (h - new_h) // 2))
            image = canvas

    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.92, 1.08))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.92, 1.08))
    return image


def prepare_image(image: Image.Image, augment: bool, rng: random.Random | None = None) -> Image.Image:
    image = pad_to_square(image.convert("RGB"))
    if augment:
        if rng is None:
            raise ValueError("Для аугментаций нужен RNG")
        image = apply_augmentations(image, rng)
    return image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)


class PlanktonDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        augment: bool = False,
        normalize: str = "imagenet",
        cnn_mean: tuple[float, float, float] | None = None,
        cnn_std: tuple[float, float, float] | None = None,
        seed: int = SEED,
    ):
        self.records = records
        self.augment = augment
        self.normalize = normalize
        self.rng = random.Random(seed)
        if normalize == "imagenet":
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        elif normalize == "cnn":
            if cnn_mean is None or cnn_std is None:
                raise ValueError("Для CNN нужны mean/std обучающей выборки")
            mean, std = cnn_mean, cnn_std
        else:
            raise ValueError(f"Неизвестный режим нормализации: {normalize}")
        self.tensor_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        rec = self.records[index]
        image = Image.open(rec["path"]).convert("RGB")
        image = prepare_image(image, augment=self.augment, rng=self.rng)
        tensor = self.tensor_tf(image)
        return tensor, rec["label"]


def compute_cnn_stats(records: list[dict], max_images: int = 400) -> tuple[list[float], list[float]]:
    """Оценка mean/std после letterbox на обучающей выборке без аугментаций."""
    to_tensor = transforms.ToTensor()
    subset = records[:max_images]
    pixels = []
    for rec in subset:
        image = prepare_image(Image.open(rec["path"]).convert("RGB"), augment=False)
        pixels.append(to_tensor(image).view(3, -1))
    stacked = torch.cat(pixels, dim=1)
    mean = stacked.mean(dim=1).tolist()
    std = stacked.std(dim=1).clamp_min(1e-6).tolist()
    return mean, std


def make_loaders(
    splits: dict,
    batch_size: int,
    augment: bool,
    normalize: str,
    cnn_mean=None,
    cnn_std=None,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    loaders = {}
    for split_name in ("train", "val", "test"):
        ds = PlanktonDataset(
            splits[split_name],
            augment=augment and split_name == "train",
            normalize=normalize,
            cnn_mean=cnn_mean,
            cnn_std=cnn_std,
            seed=SEED + {"train": 0, "val": 1, "test": 2}[split_name],
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            drop_last=False,
        )
    return loaders
