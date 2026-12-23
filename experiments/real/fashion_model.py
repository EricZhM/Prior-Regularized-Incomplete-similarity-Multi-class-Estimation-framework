from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class DeepFashionClassifierHead(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, classes))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class DeepFashionFineTuneModel(nn.Module):
    """ImageNet-1K V1 ResNet-18 with the audited 512 -> 256 -> K E7 head."""

    def __init__(self, classes: int, seed: int, pretrained: bool = True) -> None:
        super().__init__()
        if classes < 2:
            raise ValueError("DeepFashion target must have at least two classes")
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Identity()
        torch.manual_seed(int(seed))
        self.head = DeepFashionClassifierHead(classes)
        for parameter in self.parameters():
            parameter.requires_grad_(True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))


def initialize_finetune_model(classes: int, seed: int, pretrained: bool = True) -> DeepFashionFineTuneModel:
    return DeepFashionFineTuneModel(classes=classes, seed=seed, pretrained=pretrained)
