from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from .constants import FEATURE_DIM, HIDDEN_DIM, K


class E7ClassifierHead(nn.Module):
    """The fixed E7 512 -> 256 -> 10 classifier head."""

    def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = HIDDEN_DIM, classes: int = K) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def initialize_head(seed: int) -> E7ClassifierHead:
    """Use PyTorch Linear defaults under a recorded seed (E1 has no 2-layer feature head)."""
    torch.manual_seed(int(seed))
    return E7ClassifierHead()


class E7FineTuneModel(nn.Module):
    """ImageNet ResNet-18 plus the audited E7 512 -> 256 -> 10 head."""

    def __init__(self, seed: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Identity()
        self.head = initialize_head(seed)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(True)
        for parameter in self.head.parameters():
            parameter.requires_grad_(True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))


def initialize_finetune_model(seed: int, pretrained: bool = True) -> E7FineTuneModel:
    return E7FineTuneModel(seed=seed, pretrained=pretrained)
