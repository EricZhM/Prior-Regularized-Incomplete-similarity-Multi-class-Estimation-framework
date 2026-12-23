from __future__ import annotations
import json
import math
import os
import random
import time
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from methods import build_pair_objective
from .fungi import Manifest
from .fungi_model import E7FineTuneModel
from .relations import NaturalRelations, RevealStratifiedPairSampler
from .io_utils import atomic_json
from .evaluation import hungarian_alignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
@dataclass(frozen=True)
class FineTuneProtocol:
    epochs: int = 40
    steps_per_epoch: int = 200
    pair_batch_size: int = 512
    prior_batch_size: int = 1024
    backbone_lr: float = 1e-4
    head_lr: float = 1e-3
    image_micro_batch_size: int = 64
    eval_batch_size: int = 256
    eps: float = 1e-8
    amp: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)




def _array_sha256(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8")); digest.update(b"\0")
    return digest.hexdigest()


class PixelCache:
    """Memory-mapped deterministic RGB inputs; this is not a feature cache."""

    def __init__(self, array: np.ndarray, manifest: Manifest, path: Path) -> None:
        if array.shape != (len(manifest), 3, 224, 224) or array.dtype != np.uint8:
            raise AssertionError(f"Invalid pixel cache {path}: {array.shape} {array.dtype}")
        self.array = array
        self.manifest = manifest
        self.path = path
        self._normalizers: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def batch(self, indices: np.ndarray, device: torch.device) -> torch.Tensor:
        block = np.array(self.array[np.asarray(indices, dtype=np.int64)], copy=True)
        tensor = torch.from_numpy(block).to(device=device, non_blocking=True).float().div_(255.0)
        key = str(device)
        if key not in self._normalizers:
            self._normalizers[key] = (MEAN.to(device), STD.to(device))
        mean, std = self._normalizers[key]
        return tensor.sub_(mean).div_(std)


def prepare_pixel_cache(
    manifest: Manifest, paths: dict[str, Path], cache_dir: Path,
) -> tuple[PixelCache, dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pixel_path = cache_dir / f"{manifest.split}_resize256_centercrop224_uint8.npy"
    ids_path = cache_dir / f"{manifest.split}_image_ids.json"
    expected_ids_hash = _array_sha256(manifest.image_id)
    valid = False
    if pixel_path.exists() and ids_path.exists():
        ids_meta = json.loads(ids_path.read_text(encoding="utf-8"))
        valid = ids_meta.get("image_ids_sha256") == expected_ids_hash and ids_meta.get("count") == len(manifest)
    if not valid:
        if pixel_path.exists() or ids_path.exists():
            raise RuntimeError(f"Incomplete or misaligned pixel cache exists; refusing to overwrite: {pixel_path}")
        temporary = pixel_path.with_name(pixel_path.name + f".tmp.{os.getpid()}.npy")
        output = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.uint8, shape=(len(manifest), 3, 224, 224),
        )
        transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.PILToTensor(),
        ])
        started = time.perf_counter()
        for index, archive_path in enumerate(manifest.archive_paths):
            source = paths[archive_path]
            try:
                with Image.open(source) as image:
                    output[index] = transform(image.convert("RGB")).numpy()
            except Exception as error:
                raise RuntimeError(f"Failed to decode required image {source}") from error
            done = index + 1
            if done == 1 or done == len(manifest) or done % 250 == 0:
                elapsed = time.perf_counter() - started
                print(f"[pixel-cache][{manifest.split}] {done}/{len(manifest)} elapsed={elapsed:.1f}s", flush=True)
        output.flush(); del output
        os.replace(temporary, pixel_path)
        atomic_json(ids_path, {
            "split": manifest.split, "count": len(manifest),
            "image_ids_sha256": expected_ids_hash,
            "preprocessing": ["Resize(256)", "CenterCrop(224)", "PILToTensor uint8"],
            "feature_cache": False,
        })
    array = np.load(pixel_path, mmap_mode="r", allow_pickle=False)
    cache = PixelCache(array, manifest, pixel_path)
    return cache, {
        "path": str(pixel_path.resolve()), "shape": list(array.shape), "dtype": str(array.dtype),
        "image_ids_sha256": expected_ids_hash, "feature_cache": False,
    }


def _bn_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in model.named_buffers()
        if name.endswith(("running_mean", "running_var", "num_batches_tracked"))
    }


def _restore_bn(model: torch.nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    buffers = dict(model.named_buffers())
    with torch.no_grad():
        for name, value in snapshot.items():
            buffers[name].copy_(value)


def _forward_unique(
    model: E7FineTuneModel, pixels: PixelCache, indices: np.ndarray, device: torch.device,
    micro_batch: int, amp: bool, no_grad: bool,
) -> torch.Tensor:
    blocks: list[torch.Tensor] = []
    context = torch.no_grad if no_grad else torch.enable_grad
    with context():
        for start in range(0, len(indices), micro_batch):
            batch_indices = indices[start:start + micro_batch]
            images = pixels.batch(batch_indices, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(images)
            blocks.append(torch.softmax(logits.float(), dim=1))
    return torch.cat(blocks, dim=0)


def _gradient_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    total = torch.zeros((), dtype=torch.float64)
    found = False
    for parameter in parameters:
        if parameter.grad is not None:
            found = True
            total += parameter.grad.detach().double().square().sum().cpu()
    return float(torch.sqrt(total)) if found else 0.0


def _cluster_diagnostics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    raw = probabilities.argmax(axis=1).astype(np.int64)
    aligned, _ = hungarian_alignment(labels, raw, probabilities.shape[1])
    return {
        "ACC_Hungarian": 100.0 * float(np.mean(aligned == labels)),
        "NMI": float(normalized_mutual_info_score(labels, raw)),
        "ARI": float(adjusted_rand_score(labels, raw)),
        "Active_clusters": int(np.unique(raw).size),
    }


def predict_images(
    model: E7FineTuneModel, pixels: PixelCache, device: torch.device,
    batch_size: int, amp: bool,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    blocks: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for start in range(0, len(pixels.manifest), batch_size):
                indices = np.arange(start, min(start + batch_size, len(pixels.manifest)), dtype=np.int64)
                images = pixels.batch(indices, device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                    logits = model(images)
                blocks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    finally:
        model.train(was_training)
    return np.concatenate(blocks)


def _sample_step(
    method: str, relations: NaturalRelations, rsps: RevealStratifiedPairSampler,
    
    prior_rng: np.random.Generator, prior_batch_size: int,
) -> dict[str, np.ndarray]:
    if method in {"prime", "prime_no_prior"}:
        i, j, z, relation_ids = rsps.sample()
        result = {"pair_i": i, "pair_j": j, "z": z, "relation_ids": relation_ids}
    else:
        raise ValueError(method)
    if method == "prime":
        result["prior"] = prior_rng.integers(0, relations.size, size=prior_batch_size, dtype=np.int64)
    return result


def shuffled_unique_with_inverse(
    concatenated: np.ndarray, packing_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate then randomly pack images while preserving every original lookup."""
    unique, inverse = np.unique(np.asarray(concatenated, dtype=np.int64), return_inverse=True)
    permutation = packing_rng.permutation(len(unique))
    inverse_permutation = np.empty_like(permutation)
    inverse_permutation[permutation] = np.arange(len(permutation), dtype=permutation.dtype)
    shuffled_unique = unique[permutation]
    shuffled_inverse = inverse_permutation[inverse]
    if not np.array_equal(shuffled_unique[shuffled_inverse], concatenated):
        raise AssertionError("Shuffled unique packing broke image-index reconstruction")
    return shuffled_unique, shuffled_inverse


def _flatten_step_indices(
    sample: dict[str, np.ndarray], packing_rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    order = [key for key in ("pair_i", "pair_j", "prior") if key in sample]
    concatenated = np.concatenate([sample[key] for key in order])
    unique, inverse = shuffled_unique_with_inverse(concatenated, packing_rng)
    mapped: dict[str, np.ndarray] = {}
    offset = 0
    for key in order:
        count = len(sample[key]); mapped[key] = inverse[offset:offset + count]; offset += count
    return unique, mapped


def _objective_from_leaf(
    method: str, leaf: torch.Tensor, mapped: dict[str, np.ndarray], sample: dict[str, np.ndarray],
    pi: torch.Tensor, p_same: float, rho_model: float, lambda_pi: float, w_plus: float,
    protocol: FineTuneProtocol, device: torch.device,
) -> tuple[torch.Tensor, dict[str, float | bool]]:
    index = {key: torch.as_tensor(value, dtype=torch.long, device=device) for key, value in mapped.items()}
    zero = leaf.new_zeros(())
    diagnostics: dict[str, float | bool] = {}
    if method in {"prime", "prime_no_prior"}:
        p_i, p_j = leaf[index["pair_i"]], leaf[index["pair_j"]]
        z = torch.as_tensor(sample["z"], dtype=torch.float32, device=device)
        objective = build_pair_objective(
            "prime" if method == "prime" else "prime_no_prior", rho_model, protocol.eps,
            lambda_pi if method == "prime" else 0.0,
        )
        prior_probs = leaf[index["prior"]] if method == "prime" else None
        total, relation_loss, prior_loss = objective.loss_tensors(
            p_i, p_j, z, prior_probs, pi if method == "prime" else None,
            empirical_positive_rate=w_plus,
        )
        q = (p_i * p_j).sum(1)
        observed = (rho_model * q).clamp(max=1.0 - max(protocol.eps, torch.finfo(q.dtype).eps))
        pos_loss = -torch.log(observed[z == 1]).mean()
        zero_loss = -torch.log1p(-observed[z == 0]).mean()
        diagnostics.update({
            "loss_relation": float(relation_loss.detach()), "loss_positive": float(pos_loss.detach()),
            "loss_unrevealed": float(zero_loss.detach()), "loss_prior_kl": float(prior_loss.detach()),
            "mean_q_positive": float(q[z == 1].mean().detach()),
            "mean_q_unrevealed": float(q[z == 0].mean().detach()),
            "weighted_prior_loss": float((lambda_pi * prior_loss).detach()) if method == "prime" else 0.0,
        })
    else:
        raise ValueError(method)
    diagnostics["loss_total"] = float(total.detach())
    return total, diagnostics


def exact_microbatch_step(
    model: E7FineTuneModel, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
    method: str, pixels: PixelCache, sample: dict[str, np.ndarray], pi: torch.Tensor,
    p_same: float, rho_model: float, lambda_pi: float, w_plus: float,
    protocol: FineTuneProtocol, device: torch.device,
    packing_rng: np.random.Generator,
) -> dict[str, float | bool]:
    """Use the audited objective, then propagate its exact probability-space VJP in image micro-batches."""
    # Generate exactly one packing permutation; probe and actual reuse this array.
    unique, mapped = _flatten_step_indices(sample, packing_rng)
    model.train()
    snapshot = _bn_snapshot(model)
    probe = _forward_unique(model, pixels, unique, device, protocol.image_micro_batch_size, protocol.amp, True)
    _restore_bn(model, snapshot)
    leaf = probe.detach().requires_grad_(True)
    total, diagnostics = _objective_from_leaf(
        method, leaf, mapped, sample, pi, p_same, rho_model, lambda_pi, w_plus, protocol, device,
    )
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite fine-tune objective")
    objective_for_vjp = scaler.scale(total) if scaler.is_enabled() else total
    probability_gradient, = torch.autograd.grad(objective_for_vjp, leaf)
    if not torch.isfinite(probability_gradient).all():
        raise FloatingPointError("Non-finite probability-space objective gradient")
    optimizer.zero_grad(set_to_none=True)
    max_error = 0.0
    for start in range(0, len(unique), protocol.image_micro_batch_size):
        stop = min(start + protocol.image_micro_batch_size, len(unique))
        images = pixels.batch(unique[start:stop], device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=protocol.amp and device.type == "cuda"):
            logits = model(images)
        probabilities = torch.softmax(logits.float(), dim=1)
        max_error = max(max_error, float((probabilities.detach() - probe[start:stop]).abs().max()))
        torch.autograd.backward(probabilities, probability_gradient[start:stop])
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    backbone_norm = _gradient_norm(model.backbone.parameters())
    head_norm = _gradient_norm(model.head.parameters())
    if not math.isfinite(backbone_norm) or not math.isfinite(head_norm) or backbone_norm <= 0 or head_norm <= 0:
        raise FloatingPointError(f"Missing/non-finite gradients: backbone={backbone_norm}, head={head_norm}")
    for parameter in model.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError("Non-finite model gradient")
    if scaler.is_enabled():
        scaler.step(optimizer); scaler.update()
    else:
        optimizer.step()
    diagnostics.update({
        "backbone_gradient_norm": backbone_norm, "head_gradient_norm": head_norm,
        "objective_vjp_max_abs_error": max_error, "unique_images": len(unique),
    })
    return diagnostics
