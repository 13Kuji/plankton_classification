"""Запуск всех экспериментов: CNN, аугментации и четыре режима ResNet18."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from config import (
    ARTIFACTS,
    CHECKPOINTS_DIR,
    CLASSES,
    CNN_BASE,
    FIGURES_DIR,
    MAX_EPOCHS,
    NUM_WORKERS,
    RESNET_BASE,
    RESULTS_DIR,
    SEED,
)
from data import build_splits, compute_cnn_stats, make_loaders, set_seed
from engine import (
    compute_metrics,
    fit_model,
    get_device,
    make_optimizer,
    plot_confusion,
    plot_history,
    predict_loader,
    save_json,
)
from models import CustomCNN, build_resnet18, count_trainable_params
from visualize import save_aug_demo, save_class_examples, save_preprocess_demo


def cnn_experiments() -> list[dict]:
    base = deepcopy(CNN_BASE)
    return [
        {
            "name": "cnn_no_aug",
            "family": "cnn",
            "augment": False,
            "activation": base["activation"],
            "batch_size": base["batch_size"],
            "lr": base["lr"],
            "dropout": base["dropout"],
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN без аугментаций",
        },
        {
            "name": "cnn_aug_relu_bs32",
            "family": "cnn",
            "augment": True,
            "activation": "relu",
            "batch_size": 32,
            "lr": base["lr"],
            "dropout": base["dropout"],
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN с аугментациями, ReLU, batch 32",
        },
        {
            "name": "cnn_aug_leaky_bs32",
            "family": "cnn",
            "augment": True,
            "activation": "leakyrelu",
            "batch_size": 32,
            "lr": base["lr"],
            "dropout": base["dropout"],
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN с аугментациями, LeakyReLU, batch 32",
        },
        {
            "name": "cnn_aug_gelu_bs32",
            "family": "cnn",
            "augment": True,
            "activation": "gelu",
            "batch_size": 32,
            "lr": base["lr"],
            "dropout": base["dropout"],
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN с аугментациями, GELU, batch 32",
        },
        # Исследование параметров на лучшей схеме CNN: без аугментаций, один фактор за раз.
        {
            "name": "cnn_noaug_bs16",
            "family": "cnn",
            "augment": False,
            "activation": "relu",
            "batch_size": 16,
            "lr": base["lr"],
            "dropout": base["dropout"],
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN без аугментаций, batch 16",
        },
        {
            "name": "cnn_noaug_bs64",
            "family": "cnn",
            "augment": False,
            "activation": "relu",
            "batch_size": 64,
            "lr": base["lr"],
            "dropout": base["dropout"],
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN без аугментаций, batch 64",
        },
        {
            "name": "cnn_noaug_dropout02",
            "family": "cnn",
            "augment": False,
            "activation": "relu",
            "batch_size": 32,
            "lr": base["lr"],
            "dropout": 0.2,
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN без аугментаций, dropout 0.2",
        },
        {
            "name": "cnn_noaug_lr3e4",
            "family": "cnn",
            "augment": False,
            "activation": "relu",
            "batch_size": 32,
            "lr": 3e-4,
            "dropout": base["dropout"],
            "optimizer": base["optimizer"],
            "weight_decay": base["weight_decay"],
            "notes": "CNN без аугментаций, lr 3e-4",
        },
        {
            "name": "cnn_noaug_adamw",
            "family": "cnn",
            "augment": False,
            "activation": "relu",
            "batch_size": 32,
            "lr": base["lr"],
            "dropout": base["dropout"],
            "optimizer": "adamw",
            "weight_decay": base["weight_decay"],
            "notes": "CNN без аугментаций, AdamW",
        },
    ]


def resnet_experiments(augment: bool) -> list[dict]:
    modes = [
        ("resnet_fc", "fc", 1e-3, "FC"),
        ("resnet_layer4", "layer4", 1e-4, "layer4 + FC"),
        ("resnet_layer3_4", "layer3_4", 1e-4, "layer3–4 + FC"),
        ("resnet_full", "full", 5e-5, "Full fine-tuning"),
    ]
    runs = []
    for name, mode, lr, trainable in modes:
        runs.append(
            {
                "name": name,
                "family": "resnet",
                "mode": mode,
                "augment": augment,
                "batch_size": RESNET_BASE["batch_size"],
                "lr": lr,
                "optimizer": RESNET_BASE["optimizer"],
                "weight_decay": RESNET_BASE["weight_decay"],
                "trainable_layers": trainable,
                "notes": f"ResNet18, обучаются {trainable}",
            }
        )
    return runs


def run_cnn(cfg: dict, splits: dict, cnn_mean, cnn_std, device) -> dict:
    set_seed(SEED)
    loaders = make_loaders(
        splits,
        batch_size=cfg["batch_size"],
        augment=cfg["augment"],
        normalize="cnn",
        cnn_mean=tuple(cnn_mean),
        cnn_std=tuple(cnn_std),
        num_workers=NUM_WORKERS,
    )
    model = CustomCNN(
        num_classes=len(CLASSES),
        activation=cfg["activation"],
        dropout=cfg["dropout"],
    ).to(device)
    optimizer = make_optimizer(model, cfg["optimizer"], cfg["lr"], cfg["weight_decay"])
    ckpt = CHECKPOINTS_DIR / f"{cfg['name']}.pt"
    fit = fit_model(
        model,
        loaders,
        optimizer,
        device,
        run_name=cfg["name"],
        checkpoint_path=ckpt,
        resnet_mode=None,
    )
    return finalize_run(cfg, model, loaders, device, fit, trainable_layers="all CNN")


def run_resnet(cfg: dict, splits: dict, device) -> dict:
    set_seed(SEED)
    loaders = make_loaders(
        splits,
        batch_size=cfg["batch_size"],
        augment=cfg["augment"],
        normalize="imagenet",
        num_workers=NUM_WORKERS,
    )
    model = build_resnet18(len(CLASSES), cfg["mode"]).to(device)
    optimizer = make_optimizer(model, cfg["optimizer"], cfg["lr"], cfg["weight_decay"])
    ckpt = CHECKPOINTS_DIR / f"{cfg['name']}.pt"
    fit = fit_model(
        model,
        loaders,
        optimizer,
        device,
        run_name=cfg["name"],
        checkpoint_path=ckpt,
        resnet_mode=cfg["mode"],
    )
    return finalize_run(
        cfg, model, loaders, device, fit, trainable_layers=cfg["trainable_layers"]
    )


def finalize_run(cfg, model, loaders, device, fit, trainable_layers: str) -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    history_path = FIGURES_DIR / f"{cfg['name']}_history.png"
    plot_history(fit["history"], history_path, cfg["name"])

    test_stats = predict_loader(model, loaders["test"], device)
    metrics = compute_metrics(test_stats["labels"], test_stats["preds"])
    cm_path = FIGURES_DIR / f"{cfg['name']}_cm.png"
    plot_confusion(metrics["confusion_matrix"], cm_path, f"{cfg['name']}: confusion matrix")

    result = {
        **cfg,
        "trainable_layers": trainable_layers,
        "trainable_params": count_trainable_params(model),
        "best_epoch": fit["best_epoch"],
        "best_val_macro_f1": fit["best_val_macro_f1"],
        "history": fit["history"],
        "test": metrics,
        "history_plot": str(history_path),
        "cm_plot": str(cm_path),
        "max_epochs": MAX_EPOCHS,
    }
    save_json(RESULTS_DIR / f"{cfg['name']}.json", result)
    print(
        f"== {cfg['name']} test acc={metrics['accuracy']:.3f} "
        f"macroF1={metrics['f1_macro']:.3f} best_epoch={fit['best_epoch']}"
    )
    return result


def pick_best_cnn(results: list[dict]) -> dict:
    cnn = [r for r in results if r["family"] == "cnn"]
    return max(cnn, key=lambda r: (r["best_val_macro_f1"], r["test"]["f1_macro"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Имена запусков")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    device = get_device()
    print("device:", device)
    splits = build_splits()
    save_class_examples()
    save_preprocess_demo()
    save_aug_demo()

    stats_path = ARTIFACTS / "cnn_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        cnn_mean, cnn_std = stats["mean"], stats["std"]
    else:
        cnn_mean, cnn_std = compute_cnn_stats(splits["train"])
        save_json(stats_path, {"mean": cnn_mean, "std": cnn_std})
    print("CNN mean/std:", cnn_mean, cnn_std)

    results = []
    cnn_cfgs = cnn_experiments()
    for cfg in cnn_cfgs:
        if args.only and cfg["name"] not in args.only:
            existing = RESULTS_DIR / f"{cfg['name']}.json"
            if existing.exists():
                results.append(json.loads(existing.read_text()))
            continue
        existing = RESULTS_DIR / f"{cfg['name']}.json"
        if args.skip_existing and existing.exists():
            results.append(json.loads(existing.read_text()))
            continue
        results.append(run_cnn(cfg, splits, cnn_mean, cnn_std, device))

    # Если запускали не все CNN, дочитать готовые результаты.
    for cfg in cnn_cfgs:
        path = RESULTS_DIR / f"{cfg['name']}.json"
        if path.exists() and not any(r["name"] == cfg["name"] for r in results):
            results.append(json.loads(path.read_text()))

    best_cnn = pick_best_cnn(results)
    use_aug = True
    # Для ResNet берём ту схему аугментации, которая лучше сработала на CNN.
    no_aug = next(r for r in results if r["name"] == "cnn_no_aug")
    with_aug = next(r for r in results if r["name"] == "cnn_aug_relu_bs32")
    if no_aug["best_val_macro_f1"] > with_aug["best_val_macro_f1"]:
        use_aug = False
    print("Best CNN:", best_cnn["name"], "ResNet augment:", use_aug)

    for cfg in resnet_experiments(augment=use_aug):
        if args.only and cfg["name"] not in args.only:
            continue
        existing = RESULTS_DIR / f"{cfg['name']}.json"
        if args.skip_existing and existing.exists():
            results.append(json.loads(existing.read_text()))
            continue
        results.append(run_resnet(cfg, splits, device))

    summary = {
        "best_cnn": best_cnn["name"],
        "resnet_augment": use_aug,
        "cnn_mean": cnn_mean,
        "cnn_std": cnn_std,
        "runs": [
            {
                "name": r["name"],
                "family": r["family"],
                "best_epoch": r["best_epoch"],
                "best_val_macro_f1": r["best_val_macro_f1"],
                "test_accuracy": r["test"]["accuracy"],
                "test_macro_f1": r["test"]["f1_macro"],
            }
            for r in results
        ],
    }
    save_json(ARTIFACTS / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
