from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import tarfile

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import datasets as tv_datasets
from torchvision import transforms


DATASETS = ("mnist", "fashionmnist", "kmnist", "cifar10", "stl10")
GRAY_DATASETS = {"mnist", "fashionmnist", "kmnist"}
GRAY_STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "fashionmnist": ((0.2860,), (0.3530,)),
    "kmnist": ((0.1904,), (0.3475,)),
}
CIFAR_STATS = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_STL_TAR_CACHE = {}


class STL10TarDataset(Dataset):
    """Read train/test STL-10 directly from its official archive if extraction is unavailable."""

    def __init__(self, archive: Path, split: str, transform=None) -> None:
        key = (str(archive.resolve()), split)
        if key not in _STL_TAR_CACHE:
            prefix = "train" if split == "train" else "test"
            with tarfile.open(archive, "r:gz") as tar:
                x_handle = tar.extractfile(f"stl10_binary/{prefix}_X.bin")
                y_handle = tar.extractfile(f"stl10_binary/{prefix}_y.bin")
                if x_handle is None or y_handle is None:
                    raise RuntimeError(f"Missing {prefix} data in {archive}")
                raw_x, raw_y = x_handle.read(), y_handle.read()
            data = np.frombuffer(raw_x, dtype=np.uint8).reshape(-1, 3, 96, 96).transpose(0, 1, 3, 2)
            labels = np.frombuffer(raw_y, dtype=np.uint8).astype(np.int64) - 1
            _STL_TAR_CACHE[key] = (data, labels)
        self.data, self.labels = _STL_TAR_CACHE[key]
        self.transform = transform

    def __len__(self): return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.data[index].transpose(1, 2, 0))
        return (self.transform(image) if self.transform else image), int(self.labels[index])


class IndexedImages(Dataset):
    """Returns images and stable local indices; labels remain outside training batches."""

    def __init__(self, base: Dataset, indices: Optional[np.ndarray] = None) -> None:
        self.base = base
        self.indices = np.arange(len(base), dtype=np.int64) if indices is None else indices

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int):
        image, _ = self.base[int(self.indices[index])]
        return image, int(index)


class EvalDataset(Dataset):
    def __init__(self, base: Dataset, indices: Optional[np.ndarray] = None) -> None:
        self.base = base
        self.indices = np.arange(len(base), dtype=np.int64) if indices is None else indices

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int):
        image, label = self.base[int(self.indices[index])]
        return image, int(label)


@dataclass(frozen=True)
class DatasetBundle:
    train: Dataset
    train_eval: Dataset
    test: Dataset
    train_labels_for_supervision_only: np.ndarray
    num_classes: int
    input_channels: int
    dataset_name: str


def _transforms(name: str, image_size: Optional[int] = None):
    if name in GRAY_DATASETS:
        mean, std = GRAY_STATS[name]
        clean = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return clean, clean
    mean, std = CIFAR_STATS
    size = image_size or 32
    resize = [transforms.Resize((32, 32))] if name == "stl10" else []
    train = transforms.Compose(resize + [
        transforms.RandomCrop(size, padding=max(4, size // 8)), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    clean = transforms.Compose(resize + [transforms.ToTensor(), transforms.Normalize(mean, std)])
    return train, clean


def _make(name: str, root: Path, train: bool, transform, download: bool):
    mapping = {
        "mnist": tv_datasets.MNIST,
        "fashionmnist": tv_datasets.FashionMNIST,
        "kmnist": tv_datasets.KMNIST,
        "cifar10": tv_datasets.CIFAR10,
    }
    if name == "stl10":
        try:
            return tv_datasets.STL10(str(root), split="train" if train else "test", transform=transform, download=download)
        except RuntimeError:
            archive = root / "stl10_binary.tar.gz"
            if not archive.exists():
                raise
            return STL10TarDataset(archive, "train" if train else "test", transform)
    return mapping[name](str(root), train=train, transform=transform, download=download)


def _targets(dataset: Dataset) -> np.ndarray:
    values = getattr(dataset, "targets", getattr(dataset, "labels", None))
    if values is None:
        raise RuntimeError("Dataset does not expose targets for the synthetic-supervision boundary")
    return np.asarray(values, dtype=np.int64)


def _stratified_subset(labels: np.ndarray, maximum: Optional[int], seed: int) -> np.ndarray:
    if maximum is None or maximum >= len(labels):
        return np.arange(len(labels), dtype=np.int64)
    if maximum < len(np.unique(labels)):
        raise ValueError("Subset size must be at least the number of classes")
    rng = np.random.default_rng(seed)
    chosen = []
    classes = np.unique(labels)
    per_class = maximum // len(classes)
    remainder = maximum % len(classes)
    for rank, cls in enumerate(classes):
        candidates = np.flatnonzero(labels == cls)
        count = per_class + int(rank < remainder)
        chosen.extend(rng.choice(candidates, count, replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=np.int64)


def load_dataset_bundle(
    name: str, root: Path, seed: int, download: bool = False,
    max_train: Optional[int] = None, max_test: Optional[int] = None,
    image_size: Optional[int] = None,
) -> DatasetBundle:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}")
    train_tf, eval_tf = _transforms(name, image_size)
    train_base = _make(name, root, True, train_tf, download)
    train_eval_base = _make(name, root, True, eval_tf, download)
    raw_train = _make(name, root, True, None, download)
    test_base = _make(name, root, False, eval_tf, download)
    train_indices = _stratified_subset(_targets(raw_train), max_train, seed)
    test_indices = _stratified_subset(_targets(test_base), max_test, seed + 100003)
    labels = _targets(raw_train)[train_indices]
    return DatasetBundle(
        train=IndexedImages(train_base, train_indices),
        train_eval=EvalDataset(train_eval_base, train_indices),
        test=EvalDataset(test_base, test_indices),
        train_labels_for_supervision_only=labels,
        num_classes=10,
        input_channels=1 if name in GRAY_DATASETS else 3,
        dataset_name=name,
    )
