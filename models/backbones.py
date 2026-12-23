from __future__ import annotations

import hashlib
from typing import Dict

import torch
from torch import nn
from torchvision import models


class GrayCNN(nn.Module):
    """CNN used by the public PRIME implementation for 28x28 gray images."""

    feature_dim = 128

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


BACKBONES = ("auto", "resnet18_imagenet")


def _resnet_encoder(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    if name == "resnet18_imagenet":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        network = models.resnet18(weights=weights)
    else:
        raise ValueError(f"Unknown ResNet backbone: {name}")
    if not pretrained:
        network.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        network.maxpool = nn.Identity()
    feature_dim = int(network.fc.in_features)
    network.fc = nn.Identity()
    network.feature_dim = feature_dim
    return network, feature_dim


class ClusterModel(nn.Module):
    def __init__(self, encoder: nn.Module, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.feature_dim = feature_dim
        self.head = nn.Linear(feature_dim, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(dataset: str, num_classes: int, backbone: str = "auto") -> ClusterModel:
    if dataset in {"mnist", "fashionmnist", "kmnist"}:
        if backbone not in {"auto"}:
            raise ValueError(f"Backbone {backbone!r} is incompatible with grayscale PRIME datasets")
        encoder = GrayCNN()
        return ClusterModel(encoder, encoder.feature_dim, num_classes)
    pretrained = False
    resolved = "resnet18_imagenet" if backbone == "auto" else backbone
    encoder, feature_dim = _resnet_encoder(resolved, pretrained=pretrained)
    return ClusterModel(encoder, feature_dim, num_classes)


def backbone_fingerprint(model: ClusterModel) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.encoder.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def clone_initial_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
