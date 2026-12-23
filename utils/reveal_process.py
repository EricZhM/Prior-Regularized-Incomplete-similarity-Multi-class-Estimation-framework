from __future__ import annotations

import numpy as np
import hashlib
from dataclasses import dataclass
from typing import Dict


MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def canonical_pairs(i, j):
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    if i.shape != j.shape:
        raise ValueError("Pair index arrays must have identical shapes")
    if np.any(i == j):
        raise AssertionError("Self-pairs are forbidden")
    return np.minimum(i, j), np.maximum(i, j)


def _mix64(values: np.ndarray) -> np.ndarray:
    # SplitMix64: stable across processes and independent of Python hash randomization.
    x = values.astype(np.uint64, copy=False)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


class FixedRevealProcess:
    """Lazy fixed S+ realization keyed by (dataset split, rho, seed, unordered pair)."""

    def __init__(self, labels_for_generation_only: np.ndarray, rho: float, seed: int, namespace: str = "") -> None:
        if not 0.0 < rho <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        self._labels = np.asarray(labels_for_generation_only, dtype=np.int64)
        self.rho = float(rho)
        self.seed = int(seed)
        self.namespace_salt = int.from_bytes(hashlib.blake2b(namespace.encode("utf-8"), digest_size=8).digest(), "little")

    def reveal(self, i, j) -> np.ndarray:
        a, b = canonical_pairs(i, j)
        if np.any(a < 0) or np.any(b >= len(self._labels)):
            raise IndexError("Pair index outside training set")
        keys = (
            a.astype(np.uint64) * np.uint64(0x9E3779B185EBCA87)
            ^ b.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
            ^ np.uint64(self.seed & 0xFFFFFFFFFFFFFFFF)
            ^ np.uint64(self.namespace_salt)
        )
        hashed = _mix64(keys)
        uniform = (hashed >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))
        same = self._labels[a] == self._labels[b]
        z = same & (uniform < self.rho)
        if np.any(z & ~same):
            raise AssertionError("Reveal correctness violated: z=1 for a different-class pair")
        return z.astype(np.float32)

    def audit(self) -> None:
        n = len(self._labels)
        if n < 2:
            raise ValueError("At least two training instances are required")
        i = np.array([0, min(1, n - 1)], dtype=np.int64)
        j = np.array([1, 0], dtype=np.int64)
        first = self.reveal(i, j)
        second = self.reveal(j, i)
        if not np.array_equal(first, second):
            raise AssertionError("Canonical pair ordering or fixed reveal audit failed")
        if not np.array_equal(first, self.reveal(i, j)):
            raise AssertionError("Reveal realization is not fixed")


def _uniform_subset_of_range(high: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Sample integer ranks without replacement in O(count) memory (Floyd's algorithm)."""
    if count < 0 or count > high:
        raise ValueError("Requested subset size is outside the source range")
    selected: set[int] = set()
    for upper in range(high - count, high):
        candidate = int(rng.integers(0, upper + 1))
        selected.add(upper if candidate in selected else candidate)
    return np.asarray(sorted(selected), dtype=np.int64)


def _unrank_pairs(ranks: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Invert lexicographic ranks in the unordered pair space C(size, 2)."""
    ranks = np.asarray(ranks, dtype=np.int64)
    width = np.longdouble(2 * size - 1)
    first = np.floor((width - np.sqrt(width * width - 8 * ranks.astype(np.longdouble))) / 2).astype(np.int64)
    starts = first * (2 * size - first - 1) // 2
    too_high = starts > ranks
    while np.any(too_high):
        first[too_high] -= 1
        starts = first * (2 * size - first - 1) // 2
        too_high = starts > ranks
    next_starts = (first + 1) * (2 * size - first - 2) // 2
    too_low = ranks >= next_starts
    while np.any(too_low):
        first[too_low] += 1
        starts = first * (2 * size - first - 1) // 2
        next_starts = (first + 1) * (2 * size - first - 2) // 2
        too_low = ranks >= next_starts
    second = first + 1 + (ranks - starts)
    return first, second


def _graph_statistics(size: int, edge_i: np.ndarray, edge_j: np.ndarray) -> Dict[str, float | int]:
    """Compute sparse undirected graph statistics with union-find and no adjacency matrix."""
    parent = np.arange(size, dtype=np.int64)
    component_size = np.ones(size, dtype=np.int64)
    degree = np.zeros(size, dtype=np.int64)

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = int(parent[root])
        while parent[node] != node:
            next_node = int(parent[node]); parent[node] = root; node = next_node
        return root

    components = size
    for left, right in zip(edge_i, edge_j):
        a, b = int(left), int(right)
        degree[a] += 1; degree[b] += 1
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            if component_size[root_a] < component_size[root_b]:
                root_a, root_b = root_b, root_a
            parent[root_b] = root_a
            component_size[root_a] += component_size[root_b]
            components -= 1
    roots = np.asarray([find(node) for node in range(size)], dtype=np.int64)
    largest = int(np.bincount(roots, minlength=size).max(initial=0))
    return {
        "num_connected_components": int(components),
        "isolated_fraction": float(np.mean(degree == 0)),
        "largest_component_fraction": float(largest / size),
        "mean_revealed_degree": float(degree.mean()),
        "median_revealed_degree": float(np.median(degree)),
        "max_revealed_degree": int(degree.max(initial=0)),
    }


@dataclass(frozen=True)
class SparseRelationSet:
    """A fixed sparse S+ realization produced from an exact relation budget.

    ``d_plus`` is the target mean revealed degree, ``rho`` is the conditional
    reveal probability P(Z=1 | true same class), and ``alpha`` is the marginal
    empirical probability P(Z=1) over all unordered training pairs.  The two
    probabilities are deliberately distinct.
    """

    size: int
    edge_i: np.ndarray
    edge_j: np.ndarray
    target_d_plus: float
    num_same_pairs: int
    rho_target: float
    rho: float
    alpha: float
    statistics: Dict[str, float | int]
    _edge_codes: np.ndarray

    @property
    def num_edges(self) -> int:
        return int(len(self.edge_i))

    @property
    def actual_d_plus(self) -> float:
        return float(2 * self.num_edges / self.size)

    def contains(self, i, j) -> np.ndarray:
        """Test S+ membership without consulting class labels."""
        a, b = canonical_pairs(i, j)
        if np.any(a < 0) or np.any(b >= self.size):
            raise IndexError("Pair index outside training set")
        codes = np.atleast_1d(a * np.int64(self.size) + b)
        locations = np.searchsorted(self._edge_codes, codes)
        valid = locations < len(self._edge_codes)
        result = np.zeros(len(codes), dtype=bool)
        result[valid] = self._edge_codes[locations[valid]] == codes[valid]
        return result

    def reveal(self, i, j) -> np.ndarray:
        return self.contains(i, j).astype(np.float32)

    def audit(self, labels_for_generation_only: np.ndarray) -> None:
        labels = np.asarray(labels_for_generation_only, dtype=np.int64)
        if len(labels) != self.size:
            raise AssertionError("Sparse relation audit received mismatched labels")
        if np.any(self.edge_i >= self.edge_j):
            raise AssertionError("Sparse S+ contains a self-pair or non-canonical edge")
        if len(np.unique(self._edge_codes)) != self.num_edges:
            raise AssertionError("Sparse S+ contains duplicate/reversed edges")
        if not np.all(labels[self.edge_i] == labels[self.edge_j]):
            raise AssertionError("Sparse S+ contains a different-class edge")
        expected_alpha = self.num_edges / (self.size * (self.size - 1) / 2)
        if not np.isclose(self.alpha, expected_alpha):
            raise AssertionError("alpha must be |S+| / C(n,2)")


def generate_sparse_relation_set(labels_for_generation_only: np.ndarray, d_plus: float, seed: int) -> SparseRelationSet:
    """Uniformly sample an exact S+ budget without enumerating O(n^2) pairs.

    The requested budget is M=round(n*d_plus/2). Global ranks across the
    disjoint per-class combination spaces are sampled uniformly without
    replacement, so every true same-class pair has equal inclusion probability.
    Labels are used only inside this synthetic-supervision construction step.
    """
    labels = np.asarray(labels_for_generation_only, dtype=np.int64)
    size = len(labels)
    if size < 2 or d_plus <= 0:
        raise ValueError("Sparse relation generation needs n >= 2 and d_plus > 0")
    classes = np.unique(labels)
    by_class = [np.flatnonzero(labels == label) for label in classes]
    pair_counts = np.asarray([len(indices) * (len(indices) - 1) // 2 for indices in by_class], dtype=np.int64)
    num_same = int(pair_counts.sum())
    budget = int(round(size * float(d_plus) / 2))
    if budget < 1 or budget > num_same:
        raise ValueError(f"Relation budget {budget} must be between 1 and N_same={num_same}")
    rng = np.random.default_rng(seed)
    ranks = _uniform_subset_of_range(num_same, budget, rng)
    cumulative = np.cumsum(pair_counts)
    class_ids = np.searchsorted(cumulative, ranks, side="right")
    previous = np.concatenate((np.zeros(1, dtype=np.int64), cumulative[:-1]))
    edge_i = np.empty(budget, dtype=np.int64)
    edge_j = np.empty(budget, dtype=np.int64)
    for class_id in np.unique(class_ids):
        mask = class_ids == class_id
        local_ranks = ranks[mask] - previous[class_id]
        local_i, local_j = _unrank_pairs(local_ranks, len(by_class[class_id]))
        edge_i[mask] = by_class[class_id][local_i]
        edge_j[mask] = by_class[class_id][local_j]
    edge_i, edge_j = canonical_pairs(edge_i, edge_j)
    codes = np.sort(edge_i * np.int64(size) + edge_j)
    total_pairs = size * (size - 1) // 2
    rho_target = size * float(d_plus) / (2 * num_same)
    relation_set = SparseRelationSet(
        size=size,
        edge_i=edge_i,
        edge_j=edge_j,
        target_d_plus=float(d_plus),
        num_same_pairs=num_same,
        rho_target=float(rho_target),
        rho=float(budget / num_same),
        alpha=float(budget / total_pairs),
        statistics=_graph_statistics(size, edge_i, edge_j),
        _edge_codes=codes,
    )
    relation_set.audit(labels)
    return relation_set
