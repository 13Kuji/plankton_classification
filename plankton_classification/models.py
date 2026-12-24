"""Собственная CNN и режимы fine-tuning предобученной ResNet18."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leakyrelu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Неизвестная активация: {name}")


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, activation: str):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            get_activation(activation),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    """Свёрточная сеть: 4 блока с 32, 64, 128 и 256 каналами."""

    def __init__(
        self,
        num_classes: int,
        activation: str = "relu",
        dropout: float = 0.4,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, activation),
            ConvBlock(32, 64, activation),
            ConvBlock(64, 128, activation),
            ConvBlock(128, 256, activation),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, hidden_dim),
            get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18(num_classes: int, mode: str) -> nn.Module:
    """mode: fc | layer4 | layer3_4 | full."""
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    for param in model.parameters():
        param.requires_grad = False

    trainable_prefixes = {
        "fc": ("fc.",),
        "layer4": ("layer4.", "fc."),
        "layer3_4": ("layer3.", "layer4.", "fc."),
        "full": None,
    }
    if mode not in trainable_prefixes:
        raise ValueError(f"Неизвестный режим ResNet: {mode}")

    prefixes = trainable_prefixes[mode]
    if prefixes is None:
        for param in model.parameters():
            param.requires_grad = True
    else:
        for name, param in model.named_parameters():
            if name.startswith(prefixes):
                param.requires_grad = True
    return model


def set_resnet_train_mode(model: nn.Module, mode: str) -> None:
    """Замороженные BatchNorm оставляем в eval, чтобы не портить running stats."""
    model.train()
    if mode == "full":
        return

    frozen_bn_prefixes = {
        "fc": ("",),  # все BN заморожены
        "layer4": ("conv1", "bn1", "layer1", "layer2", "layer3"),
        "layer3_4": ("conv1", "bn1", "layer1", "layer2"),
    }
    prefixes = frozen_bn_prefixes[mode]
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            if mode == "fc" or name.startswith(prefixes):
                module.eval()


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
