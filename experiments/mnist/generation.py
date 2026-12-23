"""Offline simulation boundary. This module alone consumes training labels.

Only ObservedGraph, image tensors and explicitly authorized aggregate priors
cross into the learner. oracle.json is for controller/evaluation audit only.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
import numpy as np
from torchvision.datasets import MNIST
from .common import VERSION, atomic_json, digest, file_digest, read_json, stream_seed
from .observed import ObservedGraph, pair_rank, unrank


def load_mnist(root, smoke=False):
    train, test = MNIST(str(root), train=True, download=False), MNIST(str(root), train=False, download=False)
    # Smoke subsets use fixed positions, never label-stratified selection.
    n, m = (600, 300) if smoke else (60000, 10000)
    raw_train, raw_test = train.data[:n].numpy().copy(), test.data[:m].numpy().copy()
    y_train, y_test = train.targets[:n].numpy().copy(), test.targets[:m].numpy().copy()
    if len(raw_train) != n or len(raw_test) != m:
        raise ValueError("MNIST split size mismatch")
    return raw_train, y_train, raw_test, y_test


def normalized_pixels(raw):
    x = raw.reshape(len(raw), -1).astype(np.float64) / 255.0
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)


def reveal_probabilities(mechanism, rho, labels, i, j, unit_pixels=None):
    if mechanism == "uniform":
        if rho is None or not 0 < rho < 1:
            raise ValueError("Offline uniform generation needs explicit rho_true")
        return np.full(len(i), rho, dtype=np.float64)
    if mechanism == "class_dependent":
        return np.where(labels[i] < 5, .05, .35)
    if mechanism == "feature_dependent":
        sim = np.einsum("ij,ij->i", unit_pixels[i], unit_pixels[j])
        return .05 + .30 * np.clip(sim, 0, 1)
    raise ValueError(mechanism)


def generate_graph(root, raw, labels, mechanism, rho_true, seed, progress=print):
    n = len(labels)
    data_hash = hashlib.sha256(raw.tobytes() + labels.tobytes()).hexdigest()
    identity = dict(version=VERSION, n=n, data_sha256=data_hash,
                    mechanism=mechanism, rho_true=rho_true, seed=seed, block_rows=128)
    directory = Path(root) / digest(identity)[:20]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "observed.json").exists() and (directory / "oracle.json").exists():
        audit = read_json(directory / "oracle.json")
        if audit["identity"] != identity:
            raise ValueError("Observation identity mismatch")
        graph = ObservedGraph.open(directory)
        if file_digest(directory / "revealed.u32") != graph.fingerprint:
            raise ValueError("Observation cache checksum mismatch; preserve cache for investigation")
        return graph, audit, directory
    started = time.perf_counter()
    rng = np.random.default_rng(stream_seed(seed, "observation_generation"))
    unit = normalized_pixels(raw) if mechanism == "feature_dependent" else None
    total_same = revealed = 0
    sum_r = sum_r2 = 0.
    min_r, max_r = 1., 0.
    by_class = []
    tmp = directory / "revealed.partial"
    with tmp.open("wb") as f:
        for k in range(10):
            ids = np.flatnonzero(labels == k)
            class_revealed, class_sum, class_pairs = 0, 0., len(ids) * (len(ids) - 1) // 2
            for start in range(0, len(ids), 128):
                rows = np.arange(start, min(start + 128, len(ids)))
                mask = rows[:, None] < np.arange(len(ids))[None, :]
                a, b = np.nonzero(mask)
                i, j = ids[rows[a]], ids[b]
                if not len(i):
                    continue
                if unit is not None:
                    similarities = unit[ids[rows]] @ unit[ids].T
                    r = .05 + .30 * np.clip(similarities[a, b], 0, 1)
                else:
                    r = reveal_probabilities(mechanism, rho_true, labels, i, j)
                keep = rng.random(len(i)) < r
                selected = pair_rank(i[keep], j[keep], n).astype("<u4")
                selected.tofile(f)
                count = len(selected)
                class_revealed += count
                revealed += count
                total_same += len(r)
                class_sum += float(r.sum())
                sum_r += float(r.sum())
                sum_r2 += float(np.dot(r, r))
                min_r, max_r = min(min_r, float(r.min())), max(max_r, float(r.max()))
            by_class.append(dict(class_id=k, instances=len(ids), same_pairs=class_pairs,
                                 revealed=class_revealed,
                                 mean_probability=class_sum / class_pairs if class_pairs else None))
            progress(f"graph {mechanism} rho={rho_true} seed={seed}: class={k} "
                     f"revealed={revealed:,} elapsed={time.perf_counter()-started:.1f}s")
        f.flush()
        os.fsync(f.fileno())
    if revealed == 0:
        raise ValueError("Empty positive stratum; generation is not retried with a favorable seed")
    edges = np.memmap(tmp, dtype="<u4", mode="r+", shape=(revealed,))
    edges.sort()
    edges.flush()
    del edges
    os.replace(tmp, directory / "revealed.u32")
    total = n * (n - 1) // 2
    graph_hash = file_digest(directory / "revealed.u32")
    lower, upper = (rho_true, rho_true) if mechanism == "uniform" else (.05, .35)
    counts = np.bincount(labels, minlength=10)
    audit = dict(identity=identity, rho_true=rho_true, reveal_mechanism=mechanism,
                 reveal_rate_min=lower, reveal_rate_max=upper,
                 actual_probability_min=min_r, actual_probability_max=max_r,
                 mean_same_pair_reveal_probability=sum_r / total_same,
                 std_same_pair_reveal_probability=float(np.sqrt(max(0, sum_r2 / total_same - (sum_r / total_same)**2))),
                 expected_observed_pair_density=sum_r / total,
                 empirical_reveal_rate=revealed / total_same, true_same_pairs=total_same,
                 empirical_true_prior=(counts / n).tolist(), by_class=by_class,
                 p_z_le_r_min=(revealed / total <= lower), generation_seconds=time.perf_counter()-started)
    atomic_json(directory / "oracle.json", audit)
    atomic_json(directory / "observed.json", dict(n=n, number_of_revealed_pairs=revealed,
                number_of_all_pairs=total, observed_pair_density=revealed / total,
                graph_sha256=graph_hash, format="sorted_unique_unordered_pair_rank_uint32_le"))
    return ObservedGraph.open(directory), audit, directory


def fixed_eval_pairs(root, n, count, seed):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"test_pairs_n{n}_m{count}_seed{seed}.npz"
    ranks = np.random.default_rng(seed).integers(n * (n - 1) // 2, size=count)
    i, j = unrank(ranks, n)
    if path.exists():
        with np.load(path) as z:
            if not np.array_equal(z["i"], i) or not np.array_equal(z["j"], j):
                raise ValueError("Evaluation pair cache mismatch")
    else:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, i=i, j=j)
        os.replace(tmp, path)
    fingerprint = hashlib.sha256(np.stack([i, j]).tobytes()).hexdigest()
    return i, j, fingerprint
