from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .constants import EXPECTED_RELATIONS, RSPS_PROTOCOL


def canonical_pairs(i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    return np.minimum(i, j), np.maximum(i, j)


@dataclass(frozen=True)
class NaturalRelations:
    size: int
    edge_i: np.ndarray
    edge_j: np.ndarray
    edge_codes: np.ndarray

    @property
    def num_edges(self) -> int:
        return int(len(self.edge_i))

    @property
    def total_pairs(self) -> int:
        return self.size * (self.size - 1) // 2

    @property
    def w_plus(self) -> float:
        return self.num_edges / self.total_pairs

    def contains(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        a, b = canonical_pairs(i, j)
        if np.any(a < 0) or np.any(b >= self.size) or np.any(a >= b):
            raise IndexError("Pair indices must be canonical, distinct, and in range")
        codes = a * np.int64(self.size) + b
        locations = np.searchsorted(self.edge_codes, codes)
        valid = locations < len(self.edge_codes)
        out = np.zeros(len(codes), dtype=bool)
        out[valid] = self.edge_codes[locations[valid]] == codes[valid]
        return out

    def save(self, path: Path, image_ids: tuple[str, ...]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez_compressed(
                handle, edge_i=self.edge_i, edge_j=self.edge_j,
                image_ids=np.asarray(image_ids, dtype=str), size=np.asarray(self.size),
            )


def build_natural_relations(observation_ids: tuple[str, ...]) -> NaturalRelations:
    """Build S+ solely from ObservationID; this function has no label input."""
    groups: dict[str, list[int]] = {}
    for index, observation in enumerate(observation_ids):
        groups.setdefault(observation, []).append(index)
    left: list[int] = []
    right: list[int] = []
    for members in groups.values():
        for offset, first in enumerate(members):
            for second in members[offset + 1:]:
                left.append(first)
                right.append(second)
    edge_i = np.asarray(left, dtype=np.int64)
    edge_j = np.asarray(right, dtype=np.int64)
    a, b = canonical_pairs(edge_i, edge_j)
    codes = np.sort(a * np.int64(len(observation_ids)) + b)
    if len(a) != EXPECTED_RELATIONS:
        raise AssertionError(f"Natural S+ has {len(a)} edges, expected {EXPECTED_RELATIONS}")
    if np.any(a >= b) or len(np.unique(codes)) != len(codes):
        raise AssertionError("Natural S+ contains self, reversed, or duplicate pairs")
    obs = np.asarray(observation_ids)
    if not np.all(obs[a] == obs[b]):
        raise AssertionError("Natural S+ crossed ObservationID")
    return NaturalRelations(len(observation_ids), a, b, codes)


def load_relations(path: Path, expected_image_ids: tuple[str, ...]) -> NaturalRelations:
    with np.load(path, allow_pickle=False) as data:
        image_ids = tuple(data["image_ids"].astype(str).tolist())
        if image_ids != expected_image_ids:
            raise AssertionError("Relation index/image_id alignment mismatch")
        edge_i = data["edge_i"].astype(np.int64)
        edge_j = data["edge_j"].astype(np.int64)
        size = int(data["size"])
        # Natural/legacy caches contain exactly EXPECTED_RELATIONS. Controlled
        # caches may declare a different fixed budget; the actual array length
        # must still agree with that immutable cache metadata.
        expected_relations = int(data["relation_count"]) if "relation_count" in data.files else EXPECTED_RELATIONS
    codes = np.sort(edge_i * np.int64(size) + edge_j)
    relation = NaturalRelations(size, edge_i, edge_j, codes)
    if (
        size != len(expected_image_ids) or expected_relations < 1
        or expected_relations > relation.total_pairs or relation.num_edges != expected_relations
        or np.any(edge_i < 0) or np.any(edge_j >= size) or np.any(edge_i >= edge_j)
        or len(np.unique(codes)) != relation.num_edges
    ):
        raise AssertionError("Cached relation set is invalid")
    return relation


class RevealStratifiedPairSampler:
    """Reveal-Stratified Pair Sampling (RSPS), independent of class labels.

    The revealed and unrevealed strata are sampled uniformly with replacement.
    ``s_plus`` is the only supervision object accepted; no species/class label
    array is available to this sampler.
    """

    def __init__(
        self, n: int, s_plus: NaturalRelations, b_plus: int, b_zero: int, seed: int,
    ) -> None:
        if int(n) != s_plus.size:
            raise ValueError("RSPS n must equal the fixed S+ universe size")
        if b_plus < 1 or b_zero < 1:
            raise ValueError("RSPS stratum batch sizes must be positive")
        self.relations = s_plus
        self.size = int(n)
        self.b_plus = int(b_plus)
        self.b_zero = int(b_zero)
        self.batch_size = self.b_plus + self.b_zero
        self.rng = np.random.default_rng(seed)

    def _sample_population(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        # Every unordered pair has exactly two equally likely ordered representations.
        i = self.rng.integers(0, self.size, size=count, dtype=np.int64)
        offset = self.rng.integers(1, self.size, size=count, dtype=np.int64)
        return canonical_pairs(i, (i + offset) % self.size)

    def sample(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        relation_ids = self.rng.integers(0, self.relations.num_edges, size=self.b_plus)
        positive_i = self.relations.edge_i[relation_ids]
        positive_j = self.relations.edge_j[relation_ids]
        zero_i: list[np.ndarray] = []
        zero_j: list[np.ndarray] = []
        remaining = self.b_zero
        while remaining:
            a, b = self._sample_population(max(32, remaining * 2))
            keep = ~self.relations.contains(a, b)
            take = min(remaining, int(keep.sum()))
            if take:
                zero_i.append(a[keep][:take])
                zero_j.append(b[keep][:take])
                remaining -= take
        i = np.concatenate((positive_i, *zero_i))
        j = np.concatenate((positive_j, *zero_j))
        z = np.concatenate((np.ones(self.b_plus), np.zeros(self.b_zero))).astype(np.float32)
        if np.any(self.relations.contains(i[z == 0], j[z == 0])):
            raise AssertionError("Unrevealed stratum overlaps S+")
        return i, j, z, relation_ids

    def state_dict(self) -> dict[str, Any]:
        return {
            "protocol": RSPS_PROTOCOL, "n": self.size, "B_plus": self.b_plus,
            "B_zero": self.b_zero, "rng_state": self.rng.bit_generator.state,
        }
