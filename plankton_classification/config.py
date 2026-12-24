"""Конфигурация экспериментов по классификации планктона WHOI-Plankton."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_DIR = PROJECT_ROOT / "2014"
ARTIFACTS = ROOT / "artifacts"
SPLITS_PATH = ARTIFACTS / "splits.json"
RESULTS_DIR = ARTIFACTS / "results"
FIGURES_DIR = ARTIFACTS / "figures"
CHECKPOINTS_DIR = ARTIFACTS / "checkpoints"

# Вариант K: 51–100 обучающих изображений на класс.
TRAIN_PER_CLASS = 80
VAL_PER_CLASS = 40
TEST_PER_CLASS = 80
SEED = 42
IMAGE_SIZE = 224

# 9 классов с различимой морфологией и достаточным числом изображений.
CLASSES = [
    "Leptocylindrus",
    "Cylindrotheca",
    "Rhizosolenia",
    "Chaetoceros",
    "Guinardia_delicatula",
    "Thalassiosira",
    "Dinobryon",
    "Pseudonitzschia",
    "Dactyliosolen",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 8
NUM_WORKERS = 0

# Базовые гиперпараметры собственной CNN.
CNN_BASE = {
    "activation": "relu",
    "batch_size": 32,
    "lr": 1e-3,
    "dropout": 0.4,
    "optimizer": "adam",
    "weight_decay": 1e-4,
    "hidden_dim": 128,
}

# Базовые гиперпараметры ResNet18.
RESNET_BASE = {
    "batch_size": 32,
    "optimizer": "adamw",
    "weight_decay": 1e-4,
    "dropout": 0.0,
}
