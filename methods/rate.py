"""Reveal-rate estimation from sampled candidate pairs."""
from __future__ import annotations
import argparse
from typing import List, Tuple
import numpy as np
import torch
def sample_natural_pairs(
    labels: torch.Tensor,
    pair_batch_size: int,
    rho: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    n = int(labels.shape[0])
    idx_i = torch.randint(0, n, (pair_batch_size,), device="cpu")
    offset = torch.randint(1, n, (pair_batch_size,), device="cpu")
    idx_j = (idx_i + offset) % n
    same = labels[idx_i] == labels[idx_j]
    z = torch.zeros(pair_batch_size, dtype=torch.float32)
    observed_pos = torch.rand(pair_batch_size, device="cpu") < rho
    z[same & observed_pos] = 1.0
    return idx_i.numpy(), idx_j.numpy(), z.to(device), same.to(dtype=torch.float32, device=device)

def sample_enriched_pairs(
    indices_by_class: List[np.ndarray],
    pair_batch_size: int,
    rho: float,
    same_pair_prob: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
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
    true_same = torch.from_numpy(same_mask.astype(np.float32)).to(device)
    return idx_i, idx_j, z, true_same

def estimate_rho_model(
    args: argparse.Namespace,
    labels: torch.Tensor,
    indices_by_class: List[np.ndarray],
    empirical_pi: np.ndarray,
    device: torch.device,
) -> float:
    if args.rho_model_mode == "oracle":
        return float(args.rho)
    if args.rho_model_mode == "manual":
        return float(args.rho_model)
    if args.pair_sampling not in ("natural", "enriched"):
        raise ValueError("--rho-model-mode estimated is only defined for natural/enriched pair sampling.")

    remaining = int(args.rho_estimate_pairs)
    z_sum = 0.0
    z_count = 0
    original_batch_size = args.pair_batch_size
    try:
        while remaining > 0:
            current = min(original_batch_size, remaining)
            args.pair_batch_size = current
            _, _, z, _ = sample_pairs(args, labels, indices_by_class, device)
            z_sum += float(z.detach().cpu().sum())
            z_count += int(z.numel())
            remaining -= current
    finally:
        args.pair_batch_size = original_batch_size

    p_z = z_sum / max(z_count, 1)
    if args.pair_sampling == "enriched":
        denom = max(float(args.same_pair_prob), 1e-12)
    else:
        denom = max(float(np.sum(np.square(empirical_pi))), 1e-12)
    rho_hat = p_z / denom
    return float(np.clip(rho_hat, 1e-6, 1.0))

def sample_pairs(args, labels, indices_by_class, device):
    if args.pair_sampling == 'natural':
        return sample_natural_pairs(labels, args.pair_batch_size, args.rho, device)
    return sample_enriched_pairs(indices_by_class, args.pair_batch_size, args.rho, args.same_pair_prob, device)
def same_class_probability(pi: torch.Tensor | np.ndarray, n: int, finite_sample: bool = True) -> float:
    """Return P(S_ij=1) implied by the authorized aggregate class prior.

    ``finite_sample=True`` is required when pi is the empirical proportion of
    a finite training pool and pairs are uniform distinct instances.
    """
    values = np.asarray(torch.as_tensor(pi).detach().cpu(), dtype=np.float64)
    if values.ndim != 1 or n < 2 or np.any(values < 0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("pi must be a probability vector and n must be at least two")
    population = float(np.square(values).sum())
    alpha = (n * population - 1.0) / (n - 1.0) if finite_sample else population
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"Invalid pair prior alpha={alpha}; expected 0 < alpha < 1")
    return alpha
