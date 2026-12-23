"""Reusable label-assisted offline candidate-pair sampling for PRIME add-ons.

Labels are used only inside this synthetic-supervision utility.  Consumers get
canonical dataset indices and observed ``Z`` values; hidden ``S``/class labels
are never returned by :meth:`EnrichedPairSampler.sample`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from utils.pair_sampling import PairBatch
from utils.reveal_process import canonical_pairs


PAIR_SAMPLING_CHOICES = ("uniform", "enriched_50", "revealed_stratified")
ENRICHED_PROTOCOL_VERSION = "v2_enriched50"
UNIFORM_PROTOCOL_VERSION = "v1_uniform"


@dataclass(frozen=True)
class CandidateCounts:
    candidate_same_count: int
    candidate_different_count: int
    candidate_same_fraction: float
    odd_batch_remainder_rule: str = "same_candidate_receives_one_extra"


def candidate_counts(batch_size: int) -> CandidateCounts:
    """Return the exact enriched-50 allocation (same gets an odd remainder)."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    same = (int(batch_size) + 1) // 2
    different = int(batch_size) - same
    if different == 0:
        raise ValueError("enriched_50 needs batch_size >= 2")
    return CandidateCounts(same, different, same / int(batch_size))


class EnrichedPairSampler:
    """Sample exact 50/50 true-same/true-different candidate batches.

    Within each stratum, unordered instance pairs are sampled uniformly.  Thus
    class imbalance is preserved: same-pair class weights are ``C(n_c, 2)``
    and different-pair class weights follow ``n_c n_d``.  No ``n*n`` object is
    constructed.  Pair order is shuffled on every batch and all returned pairs
    use canonical local dataset indices.
    """

    def __init__(
        self,
        labels_for_generation_only: np.ndarray,
        batch_size: int,
        seed: int,
        reveal: Any | None = None,
    ) -> None:
        labels = np.asarray(labels_for_generation_only, dtype=np.int64)
        if labels.ndim != 1 or len(labels) < 2:
            raise ValueError("labels must be a one-dimensional training-label array")
        self.batch_size = int(batch_size)
        self.counts = candidate_counts(self.batch_size)
        self.rng = np.random.default_rng(seed)
        self.reveal = reveal

        _, inverse = np.unique(labels, return_inverse=True)
        self._class_of = inverse.astype(np.int64, copy=False)
        self._order = np.argsort(self._class_of, kind="stable").astype(np.int64, copy=False)
        self._sizes = np.bincount(self._class_of).astype(np.int64, copy=False)
        self._starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(self._sizes)[:-1]))
        n = len(labels)

        same_weights = self._sizes * (self._sizes - 1) // 2
        different_weights = self._sizes * (n - self._sizes)
        if same_weights.sum() <= 0 or different_weights.sum() <= 0:
            raise ValueError("enriched_50 requires a same pair and at least two classes")
        self._same_probabilities = same_weights / same_weights.sum()
        self._different_left_probabilities = different_weights / different_weights.sum()
        self._size = n

    @property
    def candidate_same_count(self) -> int:
        return self.counts.candidate_same_count

    @property
    def candidate_different_count(self) -> int:
        return self.counts.candidate_different_count

    @property
    def candidate_same_fraction(self) -> float:
        return self.counts.candidate_same_fraction

    def _sample_same(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        classes = self.rng.choice(len(self._sizes), size=count, p=self._same_probabilities)
        sizes = self._sizes[classes]
        first = np.floor(self.rng.random(count) * sizes).astype(np.int64)
        offsets = 1 + np.floor(self.rng.random(count) * (sizes - 1)).astype(np.int64)
        second = (first + offsets) % sizes
        return self._order[self._starts[classes] + first], self._order[self._starts[classes] + second]

    def _sample_different(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        left_classes = self.rng.choice(
            len(self._sizes), size=count, p=self._different_left_probabilities,
        )
        left_sizes = self._sizes[left_classes]
        left_local = np.floor(self.rng.random(count) * left_sizes).astype(np.int64)
        left = self._order[self._starts[left_classes] + left_local]

        outside_sizes = self._size - left_sizes
        outside_rank = np.floor(self.rng.random(count) * outside_sizes).astype(np.int64)
        block_starts = self._starts[left_classes]
        sorted_rank = outside_rank + (outside_rank >= block_starts) * left_sizes
        right = self._order[sorted_rank]
        return left, right

    def sample_indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generation-only API returning canonical indices and hidden ``S``."""
        same_i, same_j = self._sample_same(self.candidate_same_count)
        diff_i, diff_j = self._sample_different(self.candidate_different_count)
        i = np.concatenate((same_i, diff_i))
        j = np.concatenate((same_j, diff_j))
        same = np.concatenate((
            np.ones(self.candidate_same_count, dtype=bool),
            np.zeros(self.candidate_different_count, dtype=bool),
        ))
        i, j = canonical_pairs(i, j)
        order = self.rng.permutation(self.batch_size)
        i, j, same = i[order], j[order], same[order]
        if np.any(i < 0) or np.any(j >= self._size) or np.any(i >= j):
            raise AssertionError("enriched sampler emitted invalid canonical indices")
        if not np.array_equal(self._class_of[i] == self._class_of[j], same):
            raise AssertionError("candidate stratum does not match stable dataset labels")
        return i, j, same

    def sample(self) -> PairBatch:
        """Trainer-facing API returning only ``(i, j, observed_Z)``."""
        if self.reveal is None:
            raise RuntimeError("sample() requires an offline reveal mechanism")
        i, j, _ = self.sample_indices()
        if hasattr(self.reveal, "reveal"):
            z = self.reveal.reveal(i, j)
        elif hasattr(self.reveal, "query"):
            z = self.reveal.query(i, j)[0]
        else:
            raise TypeError("reveal mechanism must define reveal(i,j) or query(i,j)")
        return PairBatch(i, j, np.asarray(z, dtype=np.float32))

    def sampling_config(self) -> dict[str, Any]:
        return {
            "sampling_mode": "enriched_50",
            "sampling_protocol_version": ENRICHED_PROTOCOL_VERSION,
            "batch_size": self.batch_size,
            "candidate_same_count": self.candidate_same_count,
            "candidate_different_count": self.candidate_different_count,
            "candidate_same_fraction": self.candidate_same_fraction,
            "odd_batch_remainder_rule": self.counts.odd_batch_remainder_rule,
            "candidate_sampling_disclosure": "label-assisted offline candidate sampling on training labels only",
        }
