"""Shared training I/O and deterministic initialization."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(value="cuda"):
    device = torch.device(value)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; CPU fallback is disabled.")
    return device


def fetch(dataset, indices, device):
    images = [dataset[int(index)][0] for index in indices]
    return torch.stack(images).to(device, non_blocking=True)


@torch.no_grad()
def predict(model, dataset, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    probabilities, labels = [], []
    model.eval()
    for images, target in loader:
        probs = torch.softmax(model(images.to(device)), dim=1)
        probabilities.append(probs.cpu())
        labels.append(torch.as_tensor(target))
    return torch.cat(probabilities).numpy(), torch.cat(labels).numpy()


def output_directory(path):
    path = Path(path)
    if (path / "final.pt").exists() or (path / "metrics.json").exists():
        raise FileExistsError("Completed output exists; choose another --output directory.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_final(output, model, args, metrics, optimizer=None):
    from experiments.mnist.common import atomic_json
    atomic_json(output / "metrics.json", metrics)
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    payload = {"model": model.state_dict(), "settings": settings,
               "epoch": args.epochs, "metrics": metrics}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, output / "final.pt")
    print(json.dumps(metrics, indent=2, default=str), flush=True)
