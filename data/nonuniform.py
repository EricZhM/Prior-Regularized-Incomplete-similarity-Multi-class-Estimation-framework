"""Fixed, label-isolated reveal mechanisms for PRIME E2.

The public generator objects may inspect labels only while an offline pair
schedule is constructed.  The training loop consumes the resulting integer
indices and observed Z values and never receives a generator or hidden labels.
No O(n^2) matrix is created.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from data.enriched import EnrichedPairSampler
from utils.reveal_process import canonical_pairs


def _mix64(values: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = values.astype(np.uint64, copy=False)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def deterministic_uniform(seed: int, i, j, namespace: str) -> np.ndarray:
    """Stable U[0,1) value for an unordered pair, independent of call order."""
    a, b = canonical_pairs(i, j)
    salt = int.from_bytes(hashlib.blake2b(namespace.encode("utf-8"), digest_size=8).digest(), "little")
    keys = (
        a.astype(np.uint64) * np.uint64(0x9E3779B185EBCA87)
        ^ b.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
        ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
        ^ np.uint64(salt)
    )
    hashed = _mix64(keys)
    return (hashed >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def pair_counts(labels: np.ndarray, num_classes: int) -> tuple[np.ndarray, int, int]:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.int64)
    same_by_class = counts * (counts - 1) // 2
    n = int(len(labels))
    return same_by_class, int(same_by_class.sum()), n * (n - 1) // 2


def calibrated_class_rates(
    labels: np.ndarray, num_classes: int, rho: float, low: float, high: float, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seeded 5/5 grouping with a common shift enforcing the finite-data budget."""
    if num_classes % 2:
        raise ValueError("Class-dependent E2 requires an even number of classes")
    same_by_class, total_same, _ = pair_counts(labels, num_classes)
    if total_same <= 0:
        raise ValueError("No within-class pairs are available")
    rng = np.random.default_rng(seed + 101)
    permutation = rng.permutation(num_classes)
    low_group, high_group = np.sort(permutation[: num_classes // 2]), np.sort(permutation[num_classes // 2 :])
    target = np.full(num_classes, float(high), dtype=np.float64)
    target[low_group] = float(low)
    weights = same_by_class.astype(np.float64) / total_same
    rates = target + (float(rho) - float(np.dot(weights, target)))
    if np.any((rates < 0.0) | (rates > 1.0)):
        raise ValueError(f"Calibrated class reveal probabilities are invalid: {rates.tolist()}")
    if not np.isclose(np.dot(weights, rates), rho, atol=1e-12):
        raise AssertionError("Class-dependent weighted reveal budget calibration failed")
    return rates, low_group, high_group


def _normalized_pixels(raw_pixels: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(raw_pixels[indices], dtype=np.float32).reshape(len(indices), -1) / 255.0
    norms = np.linalg.norm(values, axis=1)
    nonzero = norms > np.finfo(np.float32).tiny
    values[nonzero] /= norms[nonzero, None]
    values[~nonzero] = 0.0
    return values, nonzero


def compute_class_cosine_means(
    raw_pixels: np.ndarray, labels: np.ndarray, num_classes: int, chunk_size: int = 1024,
) -> tuple[np.ndarray, int]:
    """Exact class means without an n-by-n similarity matrix.

    The sum of squared vector norms replaces ``m`` in the requested identity,
    which is identical for unit vectors and remains correct for all-zero images.
    """
    labels = np.asarray(labels, dtype=np.int64)
    dimension = int(np.prod(raw_pixels.shape[1:]))
    sums = np.zeros((num_classes, dimension), dtype=np.float64)
    squared_norm_sums = np.zeros(num_classes, dtype=np.float64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.int64)
    zero_count = 0
    for start in range(0, len(labels), chunk_size):
        indices = np.arange(start, min(start + chunk_size, len(labels)), dtype=np.int64)
        vectors, nonzero = _normalized_pixels(raw_pixels, indices)
        zero_count += int((~nonzero).sum())
        for cls in np.unique(labels[indices]):
            selected = vectors[labels[indices] == cls].astype(np.float64, copy=False)
            sums[cls] += selected.sum(axis=0)
            squared_norm_sums[cls] += np.square(selected).sum()
    means = np.empty(num_classes, dtype=np.float64)
    for cls, count in enumerate(counts):
        if count < 2:
            raise ValueError(f"Class {cls} has fewer than two instances")
        numerator = float(np.dot(sums[cls], sums[cls]) - squared_norm_sums[cls])
        means[cls] = numerator / (count * (count - 1))
    if np.any((means < -1e-7) | (means > 1.0 + 1e-7)):
        raise FloatingPointError(f"Invalid class cosine means: {means.tolist()}")
    return means, zero_count


def extract_raw_pixels(bundle) -> np.ndarray:
    """Return original uint8 train pixels aligned to the bundle's local indices."""
    base = bundle.train.base
    values = getattr(base, "data", None)
    if values is None:
        raise RuntimeError("Dataset does not expose raw pixels required by E2 feature-dependent reveal")
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    values = np.asarray(values)
    selected = values[np.asarray(bundle.train.indices, dtype=np.int64)]
    if selected.dtype != np.uint8:
        if selected.min(initial=0) < 0 or selected.max(initial=0) > 255:
            raise ValueError("Raw pixels are outside [0,255]")
        selected = selected.astype(np.uint8)
    return selected


class RevealMechanism:
    def __init__(self, labels: np.ndarray, rho: float, seed: int, namespace: str) -> None:
        self._labels = np.asarray(labels, dtype=np.int64)
        self.rho = float(rho)
        self.seed = int(seed)
        self.namespace = namespace

    def probabilities(self, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        raise NotImplementedError

    def query(self, i, j) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        a, b = canonical_pairs(i, j)
        if np.any(a < 0) or np.any(b >= len(self._labels)):
            raise IndexError("Pair index outside training pool")
        probabilities, same, extra = self.probabilities(a, b)
        if np.any(~np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
            raise FloatingPointError("Reveal probability outside [0,1]")
        z = deterministic_uniform(self.seed, a, b, self.namespace) < probabilities
        return z.astype(np.uint8), same, probabilities, extra

    def audit_fixed(self) -> None:
        i = np.asarray([0, 1], dtype=np.int64)
        j = np.asarray([1, 0], dtype=np.int64)
        first = self.query(i, j)[0]
        if not np.array_equal(first, self.query(j, i)[0]) or not np.array_equal(first, self.query(i, j)[0]):
            raise AssertionError("Reveal is not fixed and symmetric")


class ClassDependentReveal(RevealMechanism):
    def __init__(self, labels, num_classes, rho, low, high, seed, namespace) -> None:
        super().__init__(labels, rho, seed, namespace)
        self.rates, self.low_group, self.high_group = calibrated_class_rates(
            self._labels, num_classes, rho, low, high, seed,
        )

    def probabilities(self, i, j):
        same = self._labels[i] == self._labels[j]
        probabilities = np.zeros(len(i), dtype=np.float64)
        probabilities[same] = self.rates[self._labels[i[same]]]
        return probabilities, same, {}


class FeatureDependentReveal(RevealMechanism):
    def __init__(self, labels, raw_pixels, num_classes, rho, delta, seed, namespace) -> None:
        super().__init__(labels, rho, seed, namespace)
        self.raw_pixels = raw_pixels
        self.delta = float(delta)
        self.class_means, self.zero_feature_count = compute_class_cosine_means(raw_pixels, self._labels, num_classes)

    def probabilities(self, i, j):
        same = self._labels[i] == self._labels[j]
        probabilities = np.zeros(len(i), dtype=np.float64)
        similarities = np.full(len(i), np.nan, dtype=np.float64)
        if np.any(same):
            left, _ = _normalized_pixels(self.raw_pixels, i[same])
            right, _ = _normalized_pixels(self.raw_pixels, j[same])
            similarity = np.sum(left.astype(np.float64) * right.astype(np.float64), axis=1)
            cls = self._labels[i[same]]
            candidate = self.rho * (1.0 + self.delta * (similarity - self.class_means[cls]))
            if np.any((candidate < -1e-12) | (candidate > 1.0 + 1e-12)):
                raise ValueError("Feature-dependent probability is outside [0,1]; no clipping was applied")
            probabilities[same] = candidate
            similarities[same] = similarity
        return probabilities, same, {"similarity": similarities}


class IncorrectReveal(RevealMechanism):
    def __init__(self, labels, num_classes, rho, eta, seed, namespace, candidate_same_fraction=None) -> None:
        super().__init__(labels, rho, seed, namespace)
        _, same_count, all_count = pair_counts(self._labels, num_classes)
        self.alpha = same_count / all_count
        self.candidate_same_fraction = (
            self.alpha if candidate_same_fraction is None else float(candidate_same_fraction)
        )
        self.eta = float(eta)
        self.p_same = (1.0 - self.eta) * self.rho
        q = self.candidate_same_fraction
        if not 0.0 < q < 1.0:
            raise ValueError("candidate_same_fraction must lie in (0,1)")
        # eta is P(S=0 | Z=1) under the selected candidate distribution,
        # while P(Z=1)=q*rho remains fixed.  For q=.5,rho=.2,eta=.05 this
        # gives p_same=.19 and p_diff=.01.
        self.p_diff = self.eta * self.rho * q / (1.0 - q)
        if not (0 <= self.p_same <= 1 and 0 <= self.p_diff <= 1):
            raise ValueError("Incorrect-reveal probabilities are invalid")

    def probabilities(self, i, j):
        same = self._labels[i] == self._labels[j]
        return np.where(same, self.p_same, self.p_diff), same, {}


@dataclass
class OfflinePairSchedule:
    i: np.ndarray
    j: np.ndarray
    z: np.ndarray
    stats: dict[str, Any]

    def batch(self, position: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.i[position], self.j[position], self.z[position].astype(np.float32, copy=False)


def build_offline_pair_schedule(
    size: int, batch_size: int, batches: int, pair_seed: int, mechanism: RevealMechanism,
    num_classes: int, pair_sampling: str = "uniform",
) -> OfflinePairSchedule:
    """Generate a fixed candidate stream, then seal labels away."""
    rng = np.random.default_rng(pair_seed)
    enriched = None
    if pair_sampling == "enriched_50":
        enriched = EnrichedPairSampler(mechanism._labels, batch_size, pair_seed)
    elif pair_sampling != "uniform":
        raise ValueError(f"E2 does not support pair sampling mode {pair_sampling!r}")
    left = np.empty((batches, batch_size), dtype=np.int32)
    right = np.empty_like(left)
    observed = np.empty((batches, batch_size), dtype=np.uint8)
    same_draws = np.zeros(num_classes, dtype=np.int64)
    revealed_same = np.zeros(num_classes, dtype=np.int64)
    feature_similarities: list[np.ndarray] = []
    feature_probabilities: list[np.ndarray] = []
    correct = incorrect = 0
    positive_codes: list[np.ndarray] = []
    for position in range(batches):
        if enriched is None:
            raw_i = rng.integers(0, size, size=batch_size, dtype=np.int64)
            offsets = rng.integers(1, size, size=batch_size, dtype=np.int64)
            a, b = canonical_pairs(raw_i, (raw_i + offsets) % size)
        else:
            a, b, expected_same = enriched.sample_indices()
        z, same, probabilities, extra = mechanism.query(a, b)
        if enriched is not None and not np.array_equal(same, expected_same):
            raise AssertionError("enriched candidate labels are not aligned with the reveal mechanism")
        left[position] = a.astype(np.int32); right[position] = b.astype(np.int32); observed[position] = z
        if np.any(same):
            classes = mechanism._labels[a[same]]
            same_draws += np.bincount(classes, minlength=num_classes)
            revealed_same += np.bincount(classes[z[same] == 1], minlength=num_classes)
        correct += int(np.sum((z == 1) & same)); incorrect += int(np.sum((z == 1) & ~same))
        if np.any(z):
            positive_codes.append(a[z == 1].astype(np.int64) * np.int64(size) + b[z == 1])
        similarity = extra.get("similarity")
        if similarity is not None and np.any(same):
            feature_similarities.append(similarity[same]); feature_probabilities.append(probabilities[same])
    total = batches * batch_size
    all_positive_codes = np.concatenate(positive_codes) if positive_codes else np.empty(0, dtype=np.int64)
    unique_revealed = int(len(np.unique(all_positive_codes)))
    _, n_same, n_all = pair_counts(mechanism._labels, num_classes)
    same_total = int(same_draws.sum())
    reveal_rate_same = correct / same_total if same_total else float("nan")
    different_total = total - same_total
    reveal_rate_different = incorrect / different_total if different_total else float("nan")
    total_pair_probability = (correct + incorrect) / total
    estimated_global_correct = int(round(reveal_rate_same * n_same))
    estimated_global_incorrect = int(round(reveal_rate_different * (n_all - n_same)))
    stats: dict[str, Any] = {
        "generation_scope": f"fixed_{pair_sampling}_training_pair_schedule",
        "sampling_mode": pair_sampling,
        "candidate_same_count": int(same_total),
        "candidate_different_count": int(total - same_total),
        "candidate_same_fraction": float(same_total / total),
        "per_batch_candidate_same_count": int(enriched.candidate_same_count) if enriched else None,
        "per_batch_candidate_different_count": int(enriched.candidate_different_count) if enriched else None,
        "odd_batch_remainder_rule": "same_candidate_receives_one_extra" if enriched else None,
        "schedule_pair_draws": total,
        "schedule_same_pair_draws": same_total,
        "schedule_revealed_count": correct + incorrect,
        "schedule_unique_revealed_count": unique_revealed,
        "correct_revealed_count": correct,
        "incorrect_revealed_count": incorrect,
        "actual_noise_ratio": incorrect / (correct + incorrect) if correct + incorrect else None,
        "actual_reveal_rate": reveal_rate_same,
        "actual_total_pair_reveal_probability": total_pair_probability,
        "estimated_global_revealed_count": estimated_global_correct + estimated_global_incorrect,
        "estimated_global_correct_revealed_count": estimated_global_correct,
        "estimated_global_incorrect_revealed_count": estimated_global_incorrect,
        "global_count_is_estimate": True,
        "revealed_count": correct + incorrect,
        "revealed_count_scope": "schedule draws (includes repeat draws); not an O(n^2) global enumeration",
        "per_class_same_draws": same_draws.tolist(),
        "per_class_revealed_same": revealed_same.tolist(),
        "per_class_actual_reveal_rate": [
            (float(revealed_same[k] / same_draws[k]) if same_draws[k] else None) for k in range(num_classes)
        ],
    }
    if isinstance(mechanism, ClassDependentReveal):
        stats.update({
            "class_rates": mechanism.rates.tolist(), "low_group": mechanism.low_group.tolist(),
            "high_group": mechanism.high_group.tolist(),
        })
    if isinstance(mechanism, FeatureDependentReveal):
        similarities = np.concatenate(feature_similarities)
        probabilities = np.concatenate(feature_probabilities)
        quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
        median = float(np.median(similarities))
        stats.update({
            "class_cosine_means": mechanism.class_means.tolist(),
            "zero_feature_count": mechanism.zero_feature_count,
            "similarity_quantiles": dict(zip(map(str, quantiles), np.quantile(similarities, quantiles).tolist())),
            "probability_quantiles": dict(zip(map(str, quantiles), np.quantile(probabilities, quantiles).tolist())),
            "mean_same_candidate_reveal_probability": float(probabilities.mean()),
            "probability_std": float(probabilities.std()),
            "low_similarity_mean_probability": float(probabilities[similarities <= median].mean()),
            "high_similarity_mean_probability": float(probabilities[similarities > median].mean()),
        })
    if isinstance(mechanism, IncorrectReveal):
        stats.update({"alpha": mechanism.alpha, "candidate_alpha": mechanism.candidate_same_fraction,
                      "p_same": mechanism.p_same, "p_diff": mechanism.p_diff})
    return OfflinePairSchedule(left, right, observed, stats)

class CleanReveal(RevealMechanism):
    """Fixed one-sided clean observations: same pairs use rho, others zero."""

    def probabilities(self, i, j):
        same = self._labels[i] == self._labels[j]
        return np.where(same, self.rho, 0.0), same, {}
