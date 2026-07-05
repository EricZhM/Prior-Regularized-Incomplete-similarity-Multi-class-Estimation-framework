"""PU-MCL main-loss experiment on CIFAR10/CIFAR100/SVHN/STL10 with CIFAR-style ResNet18.

This script compares hard MCL against the one-sided PU-MCL observation
likelihood on harder image datasets. Training labels are used only to construct
observed pair labels z and, for empirical prior mode, to estimate the class
prior pi. There is no supervised cross entropy and no saved model checkpoint.

Methods:
    hard_mcl:
        L = - z log(p_ij) - (1 - z) log(1 - p_ij)

    pu_mcl:
        Z_ij | x_i, x_j ~ Bernoulli(rho * p_ij)
        L = - z log(rho * p_ij) - (1 - z) log(1 - rho * p_ij)

    pu_mcl_prior:
        L = L_pu + lambda_prior * KL(pi || mean_x f(x))

    pu_mcl_prior_entropy:
        L = L_pu + lambda_prior * KL(pi || mean_x f(x))
                 + lambda_ent * mean_x H(f(x))

where:
    p_ij = f(x_i)^T f(x_j)
    f(x) = softmax(model(x))

CIFAR10 smoke test:
    python scripts/pu_mcl_cifar.py --dataset cifar10 --data-root data --download --seeds 0 --epochs 2 --steps-per-epoch 20 --pair-batch-size 128 --max-train 5000 --max-test 1000 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5

CIFAR100 smoke test:
    python scripts/pu_mcl_cifar.py --dataset cifar100 --data-root data --download --seeds 0 --epochs 2 --steps-per-epoch 20 --pair-batch-size 128 --max-train 10000 --max-test 1000 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5

CIFAR10 formal experiment:
    python scripts/pu_mcl_cifar.py --dataset cifar10 --data-root data --seeds 0 1 2 --epochs 100 --steps-per-epoch 300 --pair-batch-size 512 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5 --output-dir outputs/pu_mcl_cifar/cifar10_rho0.2_q0.5

CIFAR10 low rho:
    python scripts/pu_mcl_cifar.py --dataset cifar10 --data-root data --seeds 0 1 2 --epochs 100 --steps-per-epoch 300 --pair-batch-size 512 --rho 0.05 --pair-sampling enriched --same-pair-prob 0.5 --output-dir outputs/pu_mcl_cifar/cifar10_rho0.05_q0.5

CIFAR100 formal experiment:
    python scripts/pu_mcl_cifar.py --dataset cifar100 --data-root data --seeds 0 1 2 --epochs 150 --steps-per-epoch 400 --pair-batch-size 512 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5 --output-dir outputs/pu_mcl_cifar/cifar100_rho0.2_q0.5

CIFAR100 low rho:
    python scripts/pu_mcl_cifar.py --dataset cifar100 --data-root data --seeds 0 1 2 --epochs 150 --steps-per-epoch 400 --pair-batch-size 512 --rho 0.05 --pair-sampling enriched --same-pair-prob 0.5 --output-dir outputs/pu_mcl_cifar/cifar100_rho0.05_q0.5

CIFAR10 rho=1 sanity with prior constraints:
    python scripts/pu_mcl_cifar.py --dataset cifar10 --data-root data --seeds 0 --epochs 60 --steps-per-epoch 200 --pair-batch-size 512 --rho 1.0 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/cifar10_prior_sanity_rho1

CIFAR10 PU setting with prior constraints:
    python scripts/pu_mcl_cifar.py --dataset cifar10 --data-root data --seeds 0 --epochs 80 --steps-per-epoch 200 --pair-batch-size 512 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/cifar10_pu_prior_rho02

CIFAR10 PU setting with smaller pair batch:
    python scripts/pu_mcl_cifar.py --dataset cifar10 --data-root data --seeds 0 --epochs 80 --steps-per-epoch 300 --pair-batch-size 256 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/cifar10_pu_prior_rho02_bs256

SVHN smoke test:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --download --seeds 0 --epochs 2 --steps-per-epoch 20 --pair-batch-size 128 --max-train 5000 --max-test 1000 --rho 1.0 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 1 --eval-train-max 1000 --variants pu_mcl_prior --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 512 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/smoke_svhn

SVHN rho=1 sanity:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --seeds 0 --epochs 60 --steps-per-epoch 200 --pair-batch-size 512 --rho 1.0 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/svhn_prior_sanity_rho1

SVHN PU setting rho=0.2:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --seeds 0 --epochs 80 --steps-per-epoch 200 --pair-batch-size 512 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/svhn_pu_prior_rho02

SVHN lower rho=0.05:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --seeds 0 --epochs 80 --steps-per-epoch 200 --pair-batch-size 512 --rho 0.05 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/svhn_pu_prior_rho005

SVHN PU setting with smaller pair batch:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --seeds 0 --epochs 80 --steps-per-epoch 300 --pair-batch-size 256 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/svhn_pu_prior_rho02_bs256

SVHN no augmentation:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --seeds 0 --epochs 40 --steps-per-epoch 200 --pair-batch-size 512 --rho 0.5 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode uniform --svhn-augment none --output-dir outputs/pu_mcl_cifar/svhn_rho05_uniform_aug_none

SVHN weak augmentation:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --seeds 0 --epochs 40 --steps-per-epoch 200 --pair-batch-size 512 --rho 0.5 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode uniform --svhn-augment weak --output-dir outputs/pu_mcl_cifar/svhn_rho05_uniform_aug_weak

SVHN original crop augmentation:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --seeds 0 --epochs 40 --steps-per-epoch 200 --pair-batch-size 512 --rho 0.5 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode uniform --svhn-augment crop --output-dir outputs/pu_mcl_cifar/svhn_rho05_uniform_aug_crop

SVHN no-augmentation smoke test:
    python scripts/pu_mcl_cifar.py --dataset svhn --data-root data --download --seeds 0 --epochs 2 --steps-per-epoch 20 --pair-batch-size 128 --max-train 5000 --max-test 1000 --rho 0.5 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 1 --eval-train-max 1000 --variants pu_mcl_prior --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 512 --prior-mode uniform --svhn-augment none --output-dir outputs/pu_mcl_cifar/smoke_svhn_aug_none

STL10 PU setting:
    python scripts/pu_mcl_cifar.py --dataset stl10 --data-root data --seeds 0 --epochs 60 --steps-per-epoch 200 --pair-batch-size 512 --rho 0.2 --pair-sampling enriched --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --variants pu_mcl_prior pu_mcl_prior_entropy --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --output-dir outputs/pu_mcl_cifar/stl10_pu_prior_rho02 --download

Expected observation:
    CIFAR10 is harder than MNIST, and CIFAR100 is much harder. Natural random
    pairs are very sparse in positives for CIFAR100, so enriched pair sampling is
    the default. In enriched sampling, z=0 contains many unobserved same-class
    pairs. hard_mcl treats those false negatives as reliable negatives, while
    pu_mcl explicitly models Z_ij ~ Bernoulli(rho * f_i^T f_j). Prior variants
    test whether KL(pi || mean_x f(x)) plus optional entropy minimization reduce
    partial output-node collapse.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
_HELP_REQUESTED = any(arg in {"-h", "--help"} for arg in sys.argv[1:])

try:
    import torch
    from torch import nn
    from torch.utils.data import ConcatDataset, DataLoader, Dataset
except ImportError as exc:  # pragma: no cover
    if not _HELP_REQUESTED:
        raise

    class _DummyNN:
        Module = object

    class _DummyTorch:
        @staticmethod
        def no_grad():
            def decorator(func):
                return func

            return decorator

    torch = _DummyTorch()
    nn = _DummyNN()
    ConcatDataset = object
    DataLoader = object
    Dataset = object

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    if not _HELP_REQUESTED:
        raise SystemExit("pandas is required to write metrics.csv and summary.csv.") from exc
    pd = None

try:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
except ImportError as exc:  # pragma: no cover
    if not _HELP_REQUESTED:
        raise SystemExit(
            "scikit-learn is required for NMI/ARI. Please install sklearn/scikit-learn."
        ) from exc
    adjusted_rand_score = None
    normalized_mutual_info_score = None

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:  # pragma: no cover
    average_precision_score = None
    roc_auc_score = None

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None

try:
    from torchvision import datasets, models, transforms
except ImportError as exc:  # pragma: no cover
    if not _HELP_REQUESTED:
        raise SystemExit("torchvision is required for CIFAR loading and ResNet18.") from exc
    datasets = None
    models = None
    transforms = None


VARIANTS = ("hard_mcl", "pu_mcl", "pu_mcl_prior", "pu_mcl_prior_entropy")
DEFAULT_VARIANTS = ("hard_mcl", "pu_mcl")
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
# STL-10 is resized to 32x32 in this first version to reuse the CIFAR-style
# ResNet and training pipeline. We use CIFAR normalization as a simple,
# compatible natural-image default.
STL10_MEAN = CIFAR_MEAN
STL10_STD = CIFAR_STD
GRAY_DATASETS = {"mnist", "fashionmnist", "kmnist"}
RESNET_DATASETS = {"cifar10", "stl10", "svhn", "cifar100"}
DATASETS = tuple(sorted(GRAY_DATASETS | RESNET_DATASETS))
GRAY_STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "fashionmnist": ((0.2860,), (0.3530,)),
    "kmnist": ((0.1904,), (0.3475,)),
}


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CIFAR hard-MCL vs PU-MCL main-loss experiment."
    )
    parser.add_argument("--dataset", choices=DATASETS, default="cifar10")
    parser.add_argument(
        "--backbone",
        choices=["auto", "simple_cnn", "resnet18"],
        default="auto",
        help="Model backbone. auto uses simple_cnn for MNIST/FashionMNIST/KMNIST and resnet18 otherwise.",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--svhn-use-extra", action="store_true")
    parser.add_argument(
        "--svhn-augment",
        choices=["none", "weak", "crop"],
        default="crop",
        help="SVHN-only train augmentation. crop preserves the previous default.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS), choices=VARIANTS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--steps-per-epoch", type=int, default=300)
    parser.add_argument("--pair-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--scheduler", choices=["cosine", "none"], default="cosine")
    parser.add_argument("--rho", type=float, default=0.2)
    parser.add_argument("--lambda-prior", type=float, default=1.0)
    parser.add_argument("--lambda-ent", type=float, default=0.05)
    parser.add_argument("--prior-batch-size", type=int, default=1024)
    parser.add_argument("--prior-mode", choices=["empirical", "uniform"], default="empirical")
    parser.add_argument("--pair-sampling", choices=["natural", "enriched"], default="enriched")
    parser.add_argument("--same-pair-prob", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--eval-train-max", type=int, default=10000)
    parser.add_argument("--eval-pair-max", type=int, default=50000)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--active-threshold", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not (0.0 < args.rho <= 1.0):
        raise ValueError("--rho must be in (0, 1].")
    if not (0.0 <= args.same_pair_prob <= 1.0):
        raise ValueError("--same-pair-prob must be in [0, 1].")
    if args.epochs <= 0 or args.steps_per_epoch <= 0:
        raise ValueError("--epochs and --steps-per-epoch must be positive.")
    if args.pair_batch_size <= 0:
        raise ValueError("--pair-batch-size must be positive.")
    if args.prior_batch_size <= 0:
        raise ValueError("--prior-batch-size must be positive.")
    if args.lambda_prior < 0.0:
        raise ValueError("--lambda-prior must be non-negative.")
    if args.lambda_ent < 0.0:
        raise ValueError("--lambda-ent must be non-negative.")
    if args.eval_every <= 0:
        raise ValueError("--eval-every must be positive.")
    if args.max_train is not None and args.max_train < 2:
        raise ValueError("--max-train must be at least 2 when provided.")
    if args.max_test is not None and args.max_test < 2:
        raise ValueError("--max-test must be at least 2 when provided.")
    if args.eval_train_max is not None and args.eval_train_max <= 0:
        raise ValueError("--eval-train-max must be positive when provided.")
    if args.eval_pair_max is not None and args.eval_pair_max <= 0:
        raise ValueError("--eval-pair-max must be positive when provided.")
    if args.eval_batch_size <= 0:
        raise ValueError("--eval-batch-size must be positive.")
    if args.backbone == "simple_cnn" and args.dataset not in GRAY_DATASETS:
        raise ValueError("--backbone simple_cnn is only supported for mnist/fashionmnist/kmnist.")
    if args.backbone == "resnet18" and args.dataset in GRAY_DATASETS:
        raise ValueError("--backbone resnet18 is not supported for 1x28x28 grayscale datasets in this script.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: Optional[str]) -> torch.device:
    if device_arg is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device, but CUDA is not available.")
    return device


def num_classes(dataset_name: str) -> int:
    return 100 if dataset_name == "cifar100" else 10


def resolve_backbone(dataset_name: str, backbone: str) -> str:
    if backbone != "auto":
        return backbone
    if dataset_name in GRAY_DATASETS:
        return "simple_cnn"
    return "resnet18"


def default_output_dir(dataset_name: str) -> Path:
    return Path("outputs") / "pu_mcl_cifar" / dataset_name


def train_transform(dataset_name: str, svhn_augment: str = "crop") -> transforms.Compose:
    if dataset_name in GRAY_DATASETS:
        mean, std = GRAY_STATS[dataset_name]
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    if dataset_name == "svhn":
        ops = []
        if svhn_augment == "weak":
            ops.append(transforms.RandomCrop(32, padding=2))
        elif svhn_augment == "crop":
            ops.append(transforms.RandomCrop(32, padding=4))
        elif svhn_augment != "none":
            raise ValueError(f"Unknown SVHN augmentation mode: {svhn_augment}")
        ops.extend(
            [
                transforms.ToTensor(),
                # Common SVHN normalization constants.
                transforms.Normalize(SVHN_MEAN, SVHN_STD),
            ]
        )
        return transforms.Compose(ops)
    if dataset_name == "stl10":
        return transforms.Compose(
            [
                transforms.Resize(32),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(STL10_MEAN, STL10_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )


def eval_transform(dataset_name: str) -> transforms.Compose:
    if dataset_name in GRAY_DATASETS:
        mean, std = GRAY_STATS[dataset_name]
    elif dataset_name == "svhn":
        mean, std = SVHN_MEAN, SVHN_STD
    elif dataset_name == "stl10":
        mean, std = STL10_MEAN, STL10_STD
    else:
        mean, std = CIFAR_MEAN, CIFAR_STD
    ops = []
    if dataset_name == "stl10":
        ops.append(transforms.Resize(32))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return transforms.Compose(
        ops
    )


def dataset_cls(dataset_name: str):
    if dataset_name == "mnist":
        return datasets.MNIST
    if dataset_name == "fashionmnist":
        return datasets.FashionMNIST
    if dataset_name == "kmnist":
        return datasets.KMNIST
    if dataset_name == "cifar10":
        return datasets.CIFAR10
    if dataset_name == "cifar100":
        return datasets.CIFAR100
    if dataset_name == "stl10":
        return datasets.STL10
    return datasets.SVHN


def load_single_vision_dataset(
    dataset_name: str,
    root: Path,
    train: bool,
    transform,
    download: bool,
    svhn_split: Optional[str] = None,
) -> Dataset:
    cls = dataset_cls(dataset_name)
    try:
        if dataset_name == "svhn":
            split = svhn_split if svhn_split is not None else ("train" if train else "test")
            return cls(root=str(root), split=split, transform=transform, download=download)
        if dataset_name == "stl10":
            split = "train" if train else "test"
            return cls(root=str(root), split=split, transform=transform, download=download)
        return cls(root=str(root), train=train, transform=transform, download=download)
    except RuntimeError as exc:
        split = svhn_split if svhn_split is not None else ("train" if train else "test")
        raise RuntimeError(
            f"{dataset_name.upper()} {split} split was not found under {root}. "
            "Pass --download to download it, or set --data-root to an existing data directory."
        ) from exc


def load_train_base_dataset(dataset_name: str, root: Path, transform, download: bool, svhn_use_extra: bool) -> Dataset:
    train_ds = load_single_vision_dataset(dataset_name, root, True, transform, download)
    if dataset_name == "svhn" and svhn_use_extra:
        extra_ds = load_single_vision_dataset(
            dataset_name, root, True, transform, download, svhn_split="extra"
        )
        return ConcatDataset([train_ds, extra_ds])
    return train_ds


def subset_indices(n: int, max_items: Optional[int]) -> List[int]:
    if max_items is None:
        return list(range(n))
    return list(range(min(max_items, n)))


def normalize_labels(labels: Sequence[int], dataset_name: str) -> np.ndarray:
    labels_np = np.asarray(labels, dtype=np.int64)
    if dataset_name == "svhn" and np.any(labels_np == 10):
        print("Converted SVHN label 10 to 0.", flush=True)
        labels_np = np.where(labels_np == 10, 0, labels_np)
    return labels_np


def extract_targets(dataset: Dataset, dataset_name: str) -> np.ndarray:
    if isinstance(dataset, ConcatDataset):
        return np.concatenate([extract_targets(child, dataset_name) for child in dataset.datasets])
    if hasattr(dataset, "targets"):
        return normalize_labels(getattr(dataset, "targets"), dataset_name)
    if hasattr(dataset, "labels"):
        return normalize_labels(getattr(dataset, "labels"), dataset_name)
    raise AttributeError("Expected dataset to expose .targets or .labels.")


def get_targets(dataset: Dataset, indices: Sequence[int], dataset_name: str) -> torch.Tensor:
    targets = extract_targets(dataset, dataset_name)
    return torch.tensor([int(targets[i]) for i in indices], dtype=torch.long)


def label_distribution(labels: torch.Tensor, k: int) -> Dict[str, object]:
    labels_np = labels.cpu().numpy().astype(np.int64)
    counts = np.bincount(labels_np, minlength=k).astype(int)
    return {
        "label_min": int(labels_np.min()) if labels_np.size else None,
        "label_max": int(labels_np.max()) if labels_np.size else None,
        "unique_labels": sorted(int(v) for v in np.unique(labels_np).tolist()),
        "label_counts": {str(i): int(counts[i]) for i in range(k)},
    }


def save_label_distribution(
    output_dir: Path,
    dataset_name: str,
    k: int,
    train_labels: torch.Tensor,
    test_labels: torch.Tensor,
) -> None:
    train_dist = label_distribution(train_labels, k)
    test_dist = label_distribution(test_labels, k)
    payload = {
        "dataset": dataset_name,
        "k": k,
        "train": train_dist,
        "test": test_dist,
    }
    (output_dir / "label_distribution.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"label_min: {train_dist['label_min']}", flush=True)
    print(f"label_max: {train_dist['label_max']}", flush=True)
    print(f"unique_labels: {train_dist['unique_labels']}", flush=True)
    print(f"train_label_counts: {train_dist['label_counts']}", flush=True)
    print(f"test_label_counts: {test_dist['label_counts']}", flush=True)


def class_prior(labels: torch.Tensor, k: int) -> np.ndarray:
    counts = torch.bincount(labels.cpu(), minlength=k).float()
    return (counts / counts.sum()).numpy()


def build_indices_by_class(labels: torch.Tensor, k: int) -> List[np.ndarray]:
    labels_np = labels.cpu().numpy()
    indices_by_class = [np.where(labels_np == cls_id)[0].astype(np.int64) for cls_id in range(k)]
    empty = [cls_id for cls_id, idxs in enumerate(indices_by_class) if len(idxs) == 0]
    if empty:
        raise ValueError(
            f"Some classes have no samples after subsetting: {empty}. "
            "Increase --max-train or use a stratified subset."
        )
    return indices_by_class


def make_resnet18_cifar(k: int) -> nn.Module:
    try:
        model = models.resnet18(weights=None)
    except TypeError:  # Older torchvision.
        model = models.resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, k)
    return model


class SimpleCNN(nn.Module):
    """Small MNIST-style CNN copied from scripts/pu_mcl_mnist.py."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def make_model(k: int, backbone: str) -> nn.Module:
    if backbone == "simple_cnn":
        return SimpleCNN(k)
    if backbone == "resnet18":
        return make_resnet18_cifar(k)
    raise ValueError(f"Unknown backbone: {backbone}")


def expected_z_pos_rate(pair_sampling: str, rho: float, pi: np.ndarray, same_pair_prob: float) -> float:
    if pair_sampling == "natural":
        return float(rho * np.sum(np.square(pi)))
    return float(rho * same_pair_prob)


def fetch_batch(dataset: Dataset, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    images = [dataset[int(idx)][0] for idx in indices]
    return torch.stack(images, dim=0).to(device, non_blocking=True)


def sample_natural_pairs(
    labels: torch.Tensor,
    pair_batch_size: int,
    rho: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    n = int(labels.shape[0])
    idx_i = torch.randint(0, n, (pair_batch_size,), device="cpu")
    offset = torch.randint(1, n, (pair_batch_size,), device="cpu")
    idx_j = (idx_i + offset) % n
    same = labels[idx_i] == labels[idx_j]
    z = torch.zeros(pair_batch_size, dtype=torch.float32)
    observed_pos = torch.rand(pair_batch_size, device="cpu") < rho
    z[same & observed_pos] = 1.0
    return idx_i.numpy(), idx_j.numpy(), z.to(device)


def sample_enriched_pairs(
    indices_by_class: List[np.ndarray],
    pair_batch_size: int,
    rho: float,
    same_pair_prob: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    k = len(indices_by_class)
    idx_i = np.empty(pair_batch_size, dtype=np.int64)
    idx_j = np.empty(pair_batch_size, dtype=np.int64)
    same_mask = np.random.rand(pair_batch_size) < same_pair_prob

    for pos in range(pair_batch_size):
        if same_mask[pos]:
            cls_id = np.random.randint(0, k)
            class_indices = indices_by_class[cls_id]
            if len(class_indices) < 2:
                raise ValueError(
                    f"Class {cls_id} has fewer than two samples; cannot sample same-class pairs."
                )
            chosen = np.random.choice(class_indices, size=2, replace=False)
            idx_i[pos], idx_j[pos] = chosen[0], chosen[1]
        else:
            cls_i = np.random.randint(0, k)
            cls_j = np.random.randint(0, k - 1)
            if cls_j >= cls_i:
                cls_j += 1
            idx_i[pos] = np.random.choice(indices_by_class[cls_i])
            idx_j[pos] = np.random.choice(indices_by_class[cls_j])

    z_np = np.zeros(pair_batch_size, dtype=np.float32)
    observed_pos = np.random.rand(pair_batch_size) < rho
    z_np[same_mask & observed_pos] = 1.0
    z = torch.from_numpy(z_np).to(device)
    return idx_i, idx_j, z


def sample_pairs(
    args: argparse.Namespace,
    labels: torch.Tensor,
    indices_by_class: List[np.ndarray],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    if args.pair_sampling == "natural":
        return sample_natural_pairs(labels, args.pair_batch_size, args.rho, device)
    return sample_enriched_pairs(
        indices_by_class,
        args.pair_batch_size,
        args.rho,
        args.same_pair_prob,
        device,
    )


def sample_prior_indices(n: int, prior_batch_size: int) -> np.ndarray:
    return np.random.randint(0, n, size=prior_batch_size, dtype=np.int64)


def pair_nll(
    variant: str,
    probs_i: torch.Tensor,
    probs_j: torch.Tensor,
    z: torch.Tensor,
    rho: float,
    eps: float,
) -> torch.Tensor:
    p_ij = torch.sum(probs_i * probs_j, dim=1).clamp(min=eps, max=1.0 - eps)
    if variant == "hard_mcl":
        return -(z * torch.log(p_ij + eps) + (1.0 - z) * torch.log(1.0 - p_ij + eps)).mean()
    if variant in ("pu_mcl", "pu_mcl_prior", "pu_mcl_prior_entropy"):
        prob_z1 = (rho * p_ij).clamp(min=eps, max=1.0 - eps)
        prob_z0 = (1.0 - rho * p_ij).clamp(min=eps, max=1.0)
        return -(z * torch.log(prob_z1 + eps) + (1.0 - z) * torch.log(prob_z0 + eps)).mean()
    raise ValueError(f"Unknown variant: {variant}")


def mean_entropy(probs: torch.Tensor, eps: float) -> torch.Tensor:
    return -torch.sum(probs * torch.log(probs + eps), dim=1).mean()


def class_prior_kl(pi: torch.Tensor, f_bar: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sum(pi * (torch.log(pi + eps) - torch.log(f_bar + eps)))


def has_prior_term(variant: str) -> bool:
    return variant in ("pu_mcl_prior", "pu_mcl_prior_entropy")


def has_entropy_term(variant: str) -> bool:
    return variant == "pu_mcl_prior_entropy"


def hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    if linear_sum_assignment is None:
        raise RuntimeError(
            "scipy is required for Hungarian accuracy. Please install scipy."
        )
    confusion = np.zeros((k, k), dtype=np.int64)
    for pred, true in zip(y_pred, y_true):
        if 0 <= pred < k and 0 <= true < k:
            confusion[pred, true] += 1
    row_ind, col_ind = linear_sum_assignment(-confusion)
    return float(confusion[row_ind, col_ind].sum() / len(y_true))


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unknown"
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_metric(value: object, digits: int = 4) -> str:
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(value_f):
        return "nan"
    return f"{value_f:.{digits}f}"


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    probs_chunks = []
    label_chunks = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        probs = torch.softmax(model(images), dim=1)
        probs_chunks.append(probs.cpu())
        label_chunks.append(labels.cpu().long())
    return torch.cat(probs_chunks, dim=0), torch.cat(label_chunks, dim=0)


def pair_similarity_metrics(
    probs: torch.Tensor,
    labels: torch.Tensor,
    max_pairs: Optional[int],
    prefix: str,
) -> Dict[str, float]:
    metrics = {
        f"{prefix}_pair_auc": float("nan"),
        f"{prefix}_pair_ap": float("nan"),
        f"{prefix}_same_q_mean": float("nan"),
        f"{prefix}_diff_q_mean": float("nan"),
        f"{prefix}_q_gap": float("nan"),
    }
    if max_pairs is None or max_pairs <= 0 or len(labels) < 2:
        return metrics

    n = int(labels.shape[0])
    pair_count = int(max_pairs)
    idx_i = np.random.randint(0, n, size=pair_count)
    offsets = np.random.randint(1, n, size=pair_count)
    idx_j = (idx_i + offsets) % n

    probs_np = probs.numpy()
    labels_np = labels.numpy()
    y_pair = (labels_np[idx_i] == labels_np[idx_j]).astype(np.int64)
    q = np.sum(probs_np[idx_i] * probs_np[idx_j], axis=1).astype(np.float64)

    same_q = q[y_pair == 1]
    diff_q = q[y_pair == 0]
    if same_q.size:
        metrics[f"{prefix}_same_q_mean"] = float(np.mean(same_q))
    if diff_q.size:
        metrics[f"{prefix}_diff_q_mean"] = float(np.mean(diff_q))
    if same_q.size and diff_q.size:
        metrics[f"{prefix}_q_gap"] = float(metrics[f"{prefix}_same_q_mean"] - metrics[f"{prefix}_diff_q_mean"])

    if np.unique(y_pair).size < 2:
        return metrics
    if roc_auc_score is None or average_precision_score is None:
        print(
            "WARNING: sklearn pair metrics are unavailable; test_pair_auc/test_pair_ap set to NaN.",
            flush=True,
        )
        return metrics
    try:
        metrics[f"{prefix}_pair_auc"] = float(roc_auc_score(y_pair, q))
        metrics[f"{prefix}_pair_ap"] = float(average_precision_score(y_pair, q))
    except Exception as exc:
        print(f"WARNING: could not compute pair recovery metrics: {exc}", flush=True)
    return metrics


def evaluate_split(
    model: nn.Module,
    dataset: Dataset,
    k: int,
    eval_batch_size: int,
    device: torch.device,
    eps: float,
    prefix: str,
    active_threshold: float,
    eval_pair_max: Optional[int] = None,
) -> Dict[str, float]:
    probs, labels = predict_probs(model, dataset, eval_batch_size, device)
    pred = torch.argmax(probs, dim=1).numpy()
    y_np = labels.numpy()

    counts = np.bincount(pred, minlength=k).astype(np.float64)
    frac = counts / counts.sum()
    max_cluster_frac = float(frac.max())
    active_clusters = int(np.sum(frac > active_threshold))
    collapse_flag = bool(max_cluster_frac > 0.95 or active_clusters <= 1)

    metrics: Dict[str, float] = {
        f"{prefix}_acc_hungarian": hungarian_acc(y_np, pred, k),
        f"{prefix}_nmi": float(normalized_mutual_info_score(y_np, pred)),
        f"{prefix}_ari": float(adjusted_rand_score(y_np, pred)),
        f"{prefix}_entropy": float(mean_entropy(probs, eps).item()),
        f"{prefix}_max_cluster_frac": max_cluster_frac,
        f"{prefix}_active_clusters": active_clusters,
    }
    for cluster_id in range(k):
        metrics[f"{prefix}_cluster_frac_{cluster_id}"] = float(frac[cluster_id])
    if prefix == "test":
        metrics["collapse_flag"] = collapse_flag
        metrics.update(pair_similarity_metrics(probs, labels, eval_pair_max, prefix))
    return metrics


def make_optimizer(args: argparse.Namespace, model: nn.Module) -> torch.optim.Optimizer:
    if args.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def make_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer):
    if args.scheduler == "none":
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)


def final_epoch_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    idx = metrics.groupby(["seed", "dataset", "variant"])["epoch"].idxmax()
    return metrics.loc[idx].sort_values(["seed", "dataset", "variant"]).reset_index(drop=True)


def train_one_variant(
    args: argparse.Namespace,
    seed: int,
    variant: str,
    k: int,
    train_dataset: Dataset,
    train_eval_dataset: Dataset,
    test_dataset: Dataset,
    labels: torch.Tensor,
    indices_by_class: List[np.ndarray],
    prior_pi: np.ndarray,
    expected_rate: float,
    active_threshold: float,
    device: torch.device,
    backbone: str,
) -> List[Dict[str, float]]:
    set_seed(seed)
    model = make_model(k, backbone).to(device)
    optimizer = make_optimizer(args, model)
    scheduler = make_scheduler(args, optimizer)
    prior_pi_t = torch.as_tensor(prior_pi, dtype=torch.float32, device=device)
    rows: List[Dict[str, float]] = []
    variant_start = time.time()
    best_acc = float("-inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total_sum = 0.0
        loss_pair_sum = 0.0
        loss_prior_sum = 0.0
        loss_entropy_sum = 0.0
        z_pos_sum = 0.0
        z_count = 0

        for _ in range(args.steps_per_epoch):
            idx_i, idx_j, z = sample_pairs(args, labels, indices_by_class, device)
            x_i = fetch_batch(train_dataset, idx_i, device)
            x_j = fetch_batch(train_dataset, idx_j, device)
            probs_i = torch.softmax(model(x_i), dim=1)
            probs_j = torch.softmax(model(x_j), dim=1)
            loss_pair = pair_nll(variant, probs_i, probs_j, z, args.rho, args.eps)
            loss_prior = loss_pair.new_tensor(0.0)
            loss_entropy = loss_pair.new_tensor(0.0)

            if has_prior_term(variant) or has_entropy_term(variant):
                prior_idx = sample_prior_indices(len(train_dataset), args.prior_batch_size)
                x_prior = fetch_batch(train_dataset, prior_idx, device)
                prior_probs = torch.softmax(model(x_prior), dim=1)
                if has_prior_term(variant):
                    loss_prior = class_prior_kl(prior_pi_t, prior_probs.mean(dim=0), args.eps)
                if has_entropy_term(variant):
                    loss_entropy = mean_entropy(prior_probs, args.eps)

            loss_total = (
                loss_pair
                + args.lambda_prior * loss_prior
                + args.lambda_ent * loss_entropy
            )

            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()
            optimizer.step()

            loss_total_sum += float(loss_total.detach().cpu())
            loss_pair_sum += float(loss_pair.detach().cpu())
            loss_prior_sum += float(loss_prior.detach().cpu())
            loss_entropy_sum += float(loss_entropy.detach().cpu())
            z_pos_sum += float(z.sum().detach().cpu())
            z_count += int(z.numel())

        if scheduler is not None:
            scheduler.step()

        loss_total = loss_total_sum / args.steps_per_epoch
        loss_pair = loss_pair_sum / args.steps_per_epoch
        loss_prior = loss_prior_sum / args.steps_per_epoch
        loss_entropy = loss_entropy_sum / args.steps_per_epoch
        obs_z_pos_rate = z_pos_sum / max(z_count, 1)
        current_lr = float(optimizer.param_groups[0]["lr"])

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            train_metrics = evaluate_split(
                model,
                train_eval_dataset,
                k,
                args.eval_batch_size,
                device,
                args.eps,
                "train",
                active_threshold,
                None,
            )
            test_metrics = evaluate_split(
                model,
                test_dataset,
                k,
                args.eval_batch_size,
                device,
                args.eps,
                "test",
                active_threshold,
                args.eval_pair_max,
            )
            elapsed = time.time() - variant_start
            progress = epoch / max(args.epochs, 1)
            eta = elapsed / progress - elapsed if progress > 0 else float("nan")
            row: Dict[str, float] = {
                "seed": seed,
                "dataset": args.dataset,
                "variant": variant,
                "backbone": backbone,
                "epoch": epoch,
                "loss_total": loss_total,
                "loss_pair": loss_pair,
                "loss_prior": loss_prior,
                "loss_entropy": loss_entropy,
                "obs_z_pos_rate": obs_z_pos_rate,
                "expected_z_pos_rate": expected_rate,
                "pair_sampling": args.pair_sampling,
                "same_pair_prob": args.same_pair_prob,
                "rho": args.rho,
                "optimizer": args.optimizer,
                "lr": current_lr,
                "svhn_augment": args.svhn_augment if args.dataset == "svhn" else "na",
                "lambda_prior": args.lambda_prior,
                "lambda_ent": args.lambda_ent,
                "prior_mode": args.prior_mode,
                "prior_batch_size": args.prior_batch_size,
                **train_metrics,
                **test_metrics,
            }
            if row["test_acc_hungarian"] > best_acc:
                best_acc = float(row["test_acc_hungarian"])
                best_epoch = epoch
            rows.append(row)
            collapse_warning = " | COLLAPSE_WARNING" if bool(row["collapse_flag"]) else ""
            print(
                f"[dataset={args.dataset} | backbone={backbone} | rho={args.rho} | seed={seed} | variant={variant}]\n"
                f"epoch {epoch:03d}/{args.epochs:03d} | "
                f"loss={format_metric(loss_total)} | "
                f"acc={format_metric(row['test_acc_hungarian'])} | "
                f"nmi={format_metric(row['test_nmi'])} | "
                f"ari={format_metric(row['test_ari'])} | "
                f"entropy={format_metric(row['test_entropy'])} | "
                f"active={int(row['test_active_clusters'])} | "
                f"max_frac={format_metric(row['test_max_cluster_frac'])} | "
                f"collapse={bool(row['collapse_flag'])} | "
                f"best_acc={format_metric(best_acc)} | "
                f"elapsed={format_duration(elapsed)} | eta={format_duration(eta)} | "
                f"pair_auc={format_metric(row.get('test_pair_auc'))} | "
                f"pair_ap={format_metric(row.get('test_pair_ap'))} | "
                f"q_gap={format_metric(row.get('test_q_gap'))}"
                f"{collapse_warning}",
                flush=True,
            )

    if rows:
        final = rows[-1]
        print(
            f"[DONE] dataset={args.dataset} rho={args.rho} seed={seed} variant={variant}\n"
            f"final_acc={format_metric(final.get('test_acc_hungarian'))} | "
            f"best_acc={format_metric(best_acc)}@epoch={best_epoch} | "
            f"final_nmi={format_metric(final.get('test_nmi'))} | "
            f"final_ari={format_metric(final.get('test_ari'))} | "
            f"collapse={bool(final.get('collapse_flag'))} | "
            f"elapsed={format_duration(time.time() - variant_start)}",
            flush=True,
        )
    return rows


def make_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plots.", flush=True)
        return

    grouped = (
        metrics.groupby(["variant", "epoch"], as_index=False)
        .agg(
            test_acc_hungarian=("test_acc_hungarian", "mean"),
            test_nmi=("test_nmi", "mean"),
            test_ari=("test_ari", "mean"),
            test_max_cluster_frac=("test_max_cluster_frac", "mean"),
            loss_total=("loss_total", "mean"),
            loss_pair=("loss_pair", "mean"),
            loss_prior=("loss_prior", "mean"),
            loss_entropy=("loss_entropy", "mean"),
            test_entropy=("test_entropy", "mean"),
        )
    )
    plot_specs = [
        ("test_acc_hungarian", "test_acc_by_epoch.png", "Test Hungarian accuracy"),
        ("test_nmi", "test_nmi_by_epoch.png", "Test NMI"),
        ("test_ari", "test_ari_by_epoch.png", "Test ARI"),
        ("test_max_cluster_frac", "max_cluster_frac_by_epoch.png", "Test max cluster fraction"),
        ("loss_total", "loss_by_epoch.png", "Training loss"),
        ("loss_pair", "loss_pair_by_epoch.png", "Pair loss"),
        ("loss_prior", "loss_prior_by_epoch.png", "Prior loss"),
        ("loss_entropy", "loss_entropy_by_epoch.png", "Entropy loss"),
        ("test_entropy", "entropy_by_epoch.png", "Test entropy"),
    ]

    for metric_name, filename, ylabel in plot_specs:
        fig, ax = plt.subplots(figsize=(8, 5))
        for variant, df_v in grouped.groupby("variant"):
            ax.plot(df_v["epoch"], df_v[metric_name], label=variant)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_args(args)
    k = num_classes(args.dataset)
    backbone = resolve_backbone(args.dataset, args.backbone)
    active_threshold = args.active_threshold if args.active_threshold is not None else 0.5 / k
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir(args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    train_base = load_train_base_dataset(
        args.dataset,
        args.data_root,
        transform=train_transform(args.dataset, args.svhn_augment),
        download=args.download,
        svhn_use_extra=args.svhn_use_extra,
    )
    train_eval_base = load_train_base_dataset(
        args.dataset,
        args.data_root,
        transform=eval_transform(args.dataset),
        download=False,
        svhn_use_extra=args.svhn_use_extra,
    )
    test_base = load_single_vision_dataset(
        args.dataset,
        args.data_root,
        train=False,
        transform=eval_transform(args.dataset),
        download=args.download,
    )

    train_indices = subset_indices(len(train_base), args.max_train)
    test_indices = subset_indices(len(test_base), args.max_test)
    eval_train_limit = len(train_indices)
    if args.eval_train_max is not None:
        eval_train_limit = min(eval_train_limit, args.eval_train_max)
    train_eval_indices = train_indices[:eval_train_limit]

    train_dataset = IndexedDataset(train_base, train_indices)
    train_eval_dataset = IndexedDataset(train_eval_base, train_eval_indices)
    test_dataset = IndexedDataset(test_base, test_indices)

    labels = get_targets(train_base, train_indices, args.dataset)
    test_labels = get_targets(test_base, test_indices, args.dataset)
    if int(labels.min()) < 0 or int(labels.max()) >= k:
        raise ValueError(
            f"Labels must be in [0, {k - 1}], got min={int(labels.min())}, max={int(labels.max())}."
        )
    if int(test_labels.min()) < 0 or int(test_labels.max()) >= k:
        raise ValueError(
            f"Test labels must be in [0, {k - 1}], got min={int(test_labels.min())}, max={int(test_labels.max())}."
        )
    save_label_distribution(output_dir, args.dataset, k, labels, test_labels)
    empirical_pi = class_prior(labels, k)
    if args.prior_mode == "empirical":
        prior_pi = empirical_pi
    elif args.prior_mode == "uniform":
        prior_pi = np.full(k, 1.0 / k, dtype=np.float32)
    else:
        raise ValueError(f"Unknown prior_mode: {args.prior_mode}")

    q_same = float(np.sum(np.square(empirical_pi)))
    expected_rate = expected_z_pos_rate(args.pair_sampling, args.rho, empirical_pi, args.same_pair_prob)
    indices_by_class = build_indices_by_class(labels, k)

    print(f"dataset: {args.dataset}", flush=True)
    print(f"backbone: {backbone} (requested={args.backbone})", flush=True)
    print(f"K: {k}", flush=True)
    if args.dataset in GRAY_DATASETS:
        print("image_size=28", flush=True)
        print("input_channels=1", flush=True)
    if args.dataset == "stl10":
        print("dataset=stl10", flush=True)
        print("num_classes=10", flush=True)
        print("image_size=32", flush=True)
    if args.dataset == "svhn":
        print(f"svhn_use_extra: {args.svhn_use_extra}", flush=True)
        print(f"svhn_augment: {args.svhn_augment}", flush=True)
    print(f"device: {device}", flush=True)
    print(f"output_dir: {output_dir}", flush=True)
    print(f"train_size: {len(train_dataset)}  train_eval_size: {len(train_eval_dataset)}  test_size: {len(test_dataset)}", flush=True)
    print(f"pair_sampling: {args.pair_sampling}", flush=True)
    print(f"rho: {args.rho}", flush=True)
    print(f"same_pair_prob: {args.same_pair_prob}", flush=True)
    print(f"empirical class prior pi first values: {empirical_pi[:min(10, k)].tolist()}", flush=True)
    print(f"prior_mode: {args.prior_mode}", flush=True)
    print(f"prior target pi first values: {prior_pi[:min(10, k)].tolist()}", flush=True)
    print(f"lambda_prior: {args.lambda_prior}", flush=True)
    print(f"lambda_ent: {args.lambda_ent}", flush=True)
    print(f"prior_batch_size: {args.prior_batch_size}", flush=True)
    print(f"sum_k pi_k^2: {q_same:.6f}", flush=True)
    print(f"expected_z_pos_rate: {expected_rate:.6f}", flush=True)
    print(f"active_threshold: {active_threshold:.6f}", flush=True)
    print(f"eval_pair_max: {args.eval_pair_max}", flush=True)

    all_rows: List[Dict[str, float]] = []
    for seed in args.seeds:
        for variant in args.variants:
            print(f"\n=== seed={seed} dataset={args.dataset} variant={variant} ===", flush=True)
            try:
                all_rows.extend(
                    train_one_variant(
                        args,
                        seed,
                        variant,
                        k,
                        train_dataset,
                        train_eval_dataset,
                        test_dataset,
                        labels,
                        indices_by_class,
                        prior_pi,
                        expected_rate,
                        active_threshold,
                        device,
                        backbone,
                    )
                )
            except Exception as exc:
                print(
                    f"[FAILED] dataset={args.dataset} rho={args.rho} seed={seed} variant={variant} | reason={exc}",
                    flush=True,
                )
                raise

    metrics = pd.DataFrame(all_rows)
    summary = final_epoch_summary(metrics)
    metrics_path = output_dir / "metrics.csv"
    summary_path = output_dir / "summary.csv"
    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)

    if not args.no_plots:
        make_plots(metrics, output_dir)

    display_cols = [
        "seed",
        "dataset",
        "variant",
        "backbone",
        "loss_total",
        "loss_pair",
        "loss_prior",
        "loss_entropy",
        "obs_z_pos_rate",
        "expected_z_pos_rate",
        "svhn_augment",
        "lambda_prior",
        "lambda_ent",
        "prior_mode",
        "prior_batch_size",
        "test_acc_hungarian",
        "test_nmi",
        "test_ari",
        "test_entropy",
        "test_max_cluster_frac",
        "test_active_clusters",
        "collapse_flag",
        "test_pair_auc",
        "test_pair_ap",
        "test_same_q_mean",
        "test_diff_q_mean",
        "test_q_gap",
    ]
    display_cols = [col for col in display_cols if col in summary.columns]
    print("\nFinal summary:", flush=True)
    print(summary[display_cols].to_string(index=False), flush=True)
    print(f"\nSaved metrics: {metrics_path}", flush=True)
    print(f"Saved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
