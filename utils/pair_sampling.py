from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .reveal_process import FixedRevealProcess, SparseRelationSet, canonical_pairs


@dataclass(frozen=True)
class PairBatch:
    i: np.ndarray
    j: np.ndarray
    z: np.ndarray


class UniformPairSampler:
    """Samples distinct instances uniformly, then canonicalizes independently of S+."""

    def __init__(self, size: int, batch_size: int, seed: int, reveal: FixedRevealProcess) -> None:
        if size < 2 or batch_size < 1:
            raise ValueError("Invalid pair sampler dimensions")
        self.size = size
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.reveal = reveal

    def sample(self) -> PairBatch:
        i = self.rng.integers(0, self.size, size=self.batch_size, dtype=np.int64)
        offsets = self.rng.integers(1, self.size, size=self.batch_size, dtype=np.int64)
        j = (i + offsets) % self.size
        a, b = canonical_pairs(i, j)
        if np.any(a == b):
            raise AssertionError("Pair sampler emitted a self-pair")
        return PairBatch(a, b, self.reveal.reveal(a, b))




class StratifiedPairSampler:
    """Sample S+ and its complement separately without using class labels.

    The returned batch has a controlled positive fraction for variance
    reduction. Consumers must weight stratum means by ``relations.alpha`` to
    estimate the loss under the original uniform unordered-pair distribution.
    """

    def __init__(
        self, relations: SparseRelationSet, batch_size: int, positive_fraction: float, seed: int,
    ) -> None:
        if batch_size < 2 or not 0.0 < positive_fraction < 1.0:
            raise ValueError("Stratified sampling needs batch_size >= 2 and positive_fraction in (0,1)")
        if not 0.0 < relations.alpha < 1.0:
            raise ValueError("Stratified sampling requires nonempty positive and zero pair strata")
        self.relations = relations
        self.size = relations.size
        self.batch_size = batch_size
        self.positive_count = max(1, min(batch_size - 1, int(round(batch_size * positive_fraction))))
        self.zero_count = batch_size - self.positive_count
        self.rng = np.random.default_rng(seed)

    def sample(self) -> PairBatch:
        positive_ids = self.rng.integers(0, self.relations.num_edges, size=self.positive_count)
        positive_i = self.relations.edge_i[positive_ids]
        positive_j = self.relations.edge_j[positive_ids]
        zero_i: list[np.ndarray] = []
        zero_j: list[np.ndarray] = []
        remaining = self.zero_count
        while remaining:
            draw = max(remaining * 2, 32)
            i = self.rng.integers(0, self.size, size=draw, dtype=np.int64)
            offsets = self.rng.integers(1, self.size, size=draw, dtype=np.int64)
            a, b = canonical_pairs(i, (i + offsets) % self.size)
            keep = ~self.relations.contains(a, b)
            take = min(remaining, int(keep.sum()))
            if take:
                zero_i.append(a[keep][:take]); zero_j.append(b[keep][:take]); remaining -= take
        i = np.concatenate((positive_i, *zero_i))
        j = np.concatenate((positive_j, *zero_j))
        z = np.concatenate((np.ones(self.positive_count), np.zeros(self.zero_count))).astype(np.float32)
        if np.any(self.relations.contains(i[z == 0], j[z == 0])):
            raise AssertionError("Zero stratum contains a revealed-positive edge")
        return PairBatch(i, j, z)
