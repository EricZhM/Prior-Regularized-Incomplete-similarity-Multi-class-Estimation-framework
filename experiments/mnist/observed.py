"""Label-free public observation representation and exact RSPS sampling."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .common import read_json


def pair_rank(i, j, n):
    a, b = np.minimum(i, j).astype(np.int64), np.maximum(i, j).astype(np.int64)
    if np.any(a == b):
        raise ValueError("Self pairs are excluded")
    return a * (2 * n - a - 1) // 2 + b - a - 1


def unrank(rank, n):
    rank = np.asarray(rank, dtype=np.int64)
    starts = np.arange(n, dtype=np.int64)
    starts = starts * (2 * n - starts - 1) // 2
    i = np.searchsorted(starts, rank, side="right") - 1
    return i, rank - starts[i] + i + 1


@dataclass(frozen=True)
class ObservedGraph:
    n: int
    edges: np.ndarray
    fingerprint: str

    @classmethod
    def open(cls, directory):
        meta = read_json(directory / "observed.json")
        edges = np.memmap(directory / "revealed.u32", dtype="<u4", mode="r")
        if len(edges) != meta["number_of_revealed_pairs"]:
            raise ValueError("Incomplete observation cache")
        return cls(meta["n"], edges, meta["graph_sha256"])

    @property
    def total(self):
        return self.n * (self.n - 1) // 2

    @property
    def density(self):
        return len(self.edges) / self.total

    def contains_rank(self, ranks):
        positions = np.searchsorted(self.edges, ranks)
        return (positions < len(self.edges)) & (self.edges[np.minimum(positions, len(self.edges) - 1)] == ranks)


class RSPSSampler:
    def __init__(self, graph, batch_size, seed):
        if batch_size % 2 or not 0 < graph.density < 1:
            raise ValueError("RSPS needs an even batch and two nonempty strata")
        self.graph, self.half = graph, batch_size // 2
        self.rng = np.random.default_rng(seed)

    def sample(self):
        positive = self.graph.edges[self.rng.integers(len(self.graph.edges), size=self.half)]
        negative, remaining = [], self.half
        while remaining:
            draw = self.rng.integers(self.graph.total, size=max(32, 2 * remaining))
            kept = draw[~self.graph.contains_rank(draw)][:remaining]
            negative.append(kept)
            remaining -= len(kept)
        ranks = np.concatenate([positive, *negative]).astype(np.int64)
        i, j = unrank(ranks, self.graph.n)
        return i, j
