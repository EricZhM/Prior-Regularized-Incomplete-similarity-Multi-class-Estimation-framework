from __future__ import annotations
from pathlib import Path
from typing import Any, Iterable
import hashlib
import argparse
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from utils.metrics import clustering_metrics
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from data import DatasetBundle, IndexedImages, EvalDataset, load_dataset_bundle
from utils.reveal_process import SparseRelationSet, generate_sparse_relation_set
K = K_TRUE = NUM_CLASSES = 10
EVAL_PAIR_MAX = 10000
IF = 10
def target_counts(head_count: int) -> np.ndarray:
    """Fixed exponential long-tail counts, ordered by MNIST class id."""
    counts = np.asarray(
        [int(head_count * (1.0 / IF) ** (class_id / (NUM_CLASSES - 1))) for class_id in range(NUM_CLASSES)],
        dtype=np.int64,
    )
    if counts[0] / counts[-1] != IF:
        raise AssertionError("Endpoint counts do not realize IF=10 exactly")
    return counts


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values).astype("<i8", copy=False).tobytes()).hexdigest()


def load_or_create_manifest(
    path: Path, full_labels: np.ndarray, seed: int, head_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    expected = target_counts(head_count)
    if path.exists():
        with np.load(path, allow_pickle=False) as payload:
            indices = payload["indices"].astype(np.int64)
            saved_counts = payload["class_counts"].astype(np.int64)
            saved_seed = int(payload["seed"])
            saved_if = float(payload["imbalance_factor"])
        if saved_seed != seed or saved_if != IF or not np.array_equal(saved_counts, expected):
            raise RuntimeError(f"Existing manifest is incompatible and will not be overwritten: {path}")
    else:
        rng = np.random.default_rng(seed)
        selected: list[int] = []
        for class_id, count in enumerate(expected):
            candidates = np.flatnonzero(full_labels == class_id)
            if count > len(candidates):
                raise ValueError(
                    f"Class {class_id} has {len(candidates)} examples, fewer than requested {count}; "
                    "reduce --head-count or supply the original Table A.2 manifest"
                )
            selected.extend(rng.choice(candidates, int(count), replace=False).tolist())
        indices = np.asarray(sorted(selected), dtype=np.int64)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents a concurrent or resumed run from replacing a manifest.
        with path.open("xb") as stream:
            np.savez(
                stream, indices=indices, class_counts=expected, seed=np.int64(seed),
                imbalance_factor=np.float64(IF), head_count=np.int64(head_count),
            )
    labels = full_labels[indices]
    actual = np.bincount(labels, minlength=NUM_CLASSES)
    if not np.array_equal(actual, expected) or len(np.unique(indices)) != len(indices):
        raise AssertionError(f"Long-tail manifest audit failed: {path}")
    return indices, labels


def make_longtail_bundle(args: argparse.Namespace, seed: int, manifest_dir: Path) -> tuple[DatasetBundle, dict[str, Any]]:
    full = load_dataset_bundle("mnist", args.data_root, seed, args.download, image_size=32)
    full_labels = full.train_labels_for_supervision_only
    manifest = manifest_dir / f"seed_{seed}.npz"
    indices, labels = load_or_create_manifest(manifest, full_labels, seed, args.head_count)
    bundle = DatasetBundle(
        train=IndexedImages(full.train.base, indices),
        train_eval=EvalDataset(full.train_eval.base, indices),
        test=full.test,
        train_labels_for_supervision_only=labels,
        num_classes=NUM_CLASSES,
        input_channels=1,
        dataset_name="mnist",
    )
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    metadata = {
        "manifest": str(manifest.resolve()),
        "manifest_indices_sha256": sha256_array(indices),
        "train_indices_count": int(len(indices)),
        "train_class_counts": counts.tolist(),
        "empirical_prior": (counts / counts.sum()).tolist(),
    }
    return bundle, metadata
def perturb_prior(prior: np.ndarray, alpha: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed N(0,I) direction per seed; alpha only changes its magnitude."""
    base = np.asarray(prior, dtype=np.float64)
    if base.shape != (K,) or np.any(base <= 0) or not np.isclose(base.sum(), 1.0):
        raise ValueError("prior must be a strictly positive K-way distribution")
    xi = np.random.default_rng(seed).normal(size=K)
    if alpha == 0.0:
        return base.copy(), xi
    logits = np.log(base) + float(alpha) * xi
    logits -= logits.max()
    result = np.exp(logits)
    result /= result.sum()
    return result, xi


def empirical_prior(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=K).astype(np.float64)
    if counts.shape != (K,) or np.any(counts == 0):
        raise ValueError("all ten classes must occur in training data")
    return counts / counts.sum()


def uniform_prior() -> np.ndarray:
    return np.full(K, 0.1, dtype=np.float64)


def instance_entropy_loss(probabilities: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact instance-level PRIME+Ent term used in run_experiment.py."""
    safe = probabilities.clamp_min(eps)
    return -(probabilities * safe.log()).sum(dim=1).mean()


def active_counts(probabilities: np.ndarray) -> tuple[int, int, np.ndarray]:
    hard = np.asarray(probabilities).argmax(axis=1)
    counts = np.bincount(hard, minlength=K)
    fractions = counts / max(len(hard), 1)
    return int(np.count_nonzero(counts)), int(np.count_nonzero(fractions > 0.05)), fractions


def pair_metrics_from_bank(labels: np.ndarray, probabilities: np.ndarray, i: np.ndarray, j: np.ndarray) -> dict[str, float]:
    same = (labels[i] == labels[j]).astype(np.int64)
    q = np.sum(probabilities[i] * probabilities[j], axis=1)
    return {
        "pair_auc": float(roc_auc_score(same, q)) if len(np.unique(same)) == 2 else float("nan"),
        "pair_ap": float(average_precision_score(same, q)) if same.any() else float("nan"),
        "q_same_minus_q_diff": (float(q[same == 1].mean() - q[same == 0].mean())
                                  if same.any() and (same == 0).any() else float("nan")),
    }
def aligned_prior_kl(prior: np.ndarray, marginal: np.ndarray, eps: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Use the exact assignment and KL direction of PRIME's prior objective."""
    prior = np.asarray(prior, dtype=np.float64)
    smooth = (np.asarray(marginal, dtype=np.float64) + eps) / (1.0 + len(marginal) * eps)
    cost = -(prior[:, None] * np.log(smooth[None, :]))
    rows, cols = linear_sum_assignment(cost)
    if not np.array_equal(rows, np.arange(len(rows))):
        cols = cols[np.argsort(rows)]
    aligned = smooth[cols]
    value = float(np.sum(prior * (np.log(np.clip(prior, eps, None)) - np.log(aligned))))
    return value, aligned, cols
def graph_statistics(n: int, edge_i: np.ndarray, edge_j: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Exact S+ graph statistics; unrevealed training draws never enter here."""
    degree = np.zeros(n, dtype=np.int64)
    np.add.at(degree, edge_i, 1)
    np.add.at(degree, edge_j, 1)
    parent = np.arange(n, dtype=np.int64)
    sizes = np.ones(n, dtype=np.int64)

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = int(parent[root])
        while parent[node] != node:
            nxt = int(parent[node])
            parent[node] = root
            node = nxt
        return root

    components = n
    for left, right in zip(edge_i, edge_j):
        a, b = find(int(left)), find(int(right))
        if a == b:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] += sizes[b]
        components -= 1
    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    largest = int(np.bincount(roots, minlength=n).max(initial=0))
    zero_count = int(np.count_nonzero(degree == 0))
    stats = {
        "zero_degree_count": zero_count,
        "zero_degree_fraction": float(zero_count / n),
        "nonzero_degree_count": int(n - zero_count),
        "mean_degree": float(degree.mean()),
        "maximum_degree": int(degree.max(initial=0)),
        "number_of_connected_components": int(components),
        "largest_component_size": largest,
        "largest_component_fraction": float(largest / n),
    }
    return stats, degree


def _relation_from_prefix(
    labels: np.ndarray, ordered_i: np.ndarray, ordered_j: np.ndarray, m: int,
) -> tuple[SparseRelationSet, dict[str, Any], np.ndarray]:
    n = len(labels)
    edge_i = np.asarray(ordered_i[:m], dtype=np.int64).copy()
    edge_j = np.asarray(ordered_j[:m], dtype=np.int64).copy()
    counts = np.bincount(labels, minlength=K).astype(np.int64)
    n_same = int(np.sum(counts * (counts - 1) // 2))
    total_pairs = n * (n - 1) // 2
    stats, degree = graph_statistics(n, edge_i, edge_j)
    rho_eff = float(m / n_same)
    w_plus = float(m / total_pairs)
    relations = SparseRelationSet(
        size=n,
        edge_i=edge_i,
        edge_j=edge_j,
        target_d_plus=float(2 * m / n),
        num_same_pairs=n_same,
        rho_target=rho_eff,
        rho=rho_eff,
        alpha=w_plus,
        statistics=stats,
        _edge_codes=np.sort(edge_i * np.int64(n) + edge_j),
    )
    relations.audit(labels)
    return relations, stats, degree


def make_nested_relations(labels: np.ndarray, m_values: Iterable[int], seed: int) -> dict[int, tuple[SparseRelationSet, dict[str, Any], np.ndarray]]:
    """Create one uniform maximum-M set, randomize its order, and take prefixes.

    A uniform subset of a uniform maximum set is itself uniform.  This produces
    exactly nested budgets without enumerating the O(n^2) same-pair universe.
    """
    requested = sorted(set(int(m) for m in m_values))
    n = len(labels)
    maximum = requested[-1]
    relation_seed = int(seed + 1_000_003 * n)
    maximum_set = generate_sparse_relation_set(labels, 2.0 * maximum / n, relation_seed)
    order_rng = np.random.default_rng(seed + 2_000_003 * n)
    order = order_rng.permutation(maximum)
    ordered_i = maximum_set.edge_i[order]
    ordered_j = maximum_set.edge_j[order]
    result = {m: _relation_from_prefix(labels, ordered_i, ordered_j, m) for m in requested}
    for smaller, larger in zip(requested, requested[1:]):
        small_codes = set((result[smaller][0].edge_i * n + result[smaller][0].edge_j).tolist())
        large_codes = set((result[larger][0].edge_i * n + result[larger][0].edge_j).tolist())
        if not small_codes.issubset(large_codes):
            raise AssertionError("Nested relation invariant failed")
    return result


def _global_mapping(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    pred = probabilities.argmax(axis=1)
    matrix = np.zeros((K, K), dtype=np.int64)
    np.add.at(matrix, (pred, y_true), 1)
    rows, cols = linear_sum_assignment(matrix.max() - matrix)
    mapping = np.arange(K, dtype=np.int64)
    mapping[rows] = cols
    return mapping


def _group_metrics(y_true: np.ndarray, pred: np.ndarray, mask: np.ndarray, mapping: np.ndarray) -> tuple[float, float, float]:
    if not np.any(mask):
        return float("nan"), float("nan"), float("nan")
    truth, guesses = y_true[mask], pred[mask]
    return (
        float(np.mean(mapping[guesses] == truth)),
        float(normalized_mutual_info_score(truth, guesses)),
        float(adjusted_rand_score(truth, guesses)),
    )


def training_metrics(y_true: np.ndarray, probabilities: np.ndarray, degree: np.ndarray) -> dict[str, float]:
    pred = probabilities.argmax(axis=1)
    mapping = _global_mapping(y_true, probabilities)
    zero = degree == 0
    zero_acc, zero_nmi, zero_ari = _group_metrics(y_true, pred, zero, mapping)
    nonzero_acc, nonzero_nmi, nonzero_ari = _group_metrics(y_true, pred, ~zero, mapping)
    return {
        "train_acc_hungarian": float(np.mean(mapping[pred] == y_true)),
        "train_zero_degree_acc": zero_acc,
        "train_nonzero_degree_acc": nonzero_acc,
        "train_zero_degree_nmi": zero_nmi,
        "train_nonzero_degree_nmi": nonzero_nmi,
        "train_zero_degree_ari": zero_ari,
        "train_nonzero_degree_ari": nonzero_ari,
        "train_zero_degree_metric_note": "" if np.any(zero) else "NaN: zero-degree subset is empty",
        "train_nonzero_degree_metric_note": "" if np.any(~zero) else "NaN: nonzero-degree subset is empty",
    }
def rectangular_clustering_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    """Strict one-to-one Hungarian accuracy on a K_model x K_true matrix.

    Rectangular assignment matches min(K_model, K_true) pairs.  Samples in
    unmatched predicted clusters are errors; no many-to-one majority remapping
    is performed.
    """
    truth = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or len(probs) != len(truth) or len(truth) == 0:
        raise ValueError("Expected nonempty probabilities [n,K_model] aligned with y_true")
    if np.any(truth < 0) or np.any(truth >= K_TRUE):
        raise ValueError("E5 ground truth must stay in the ten-class FashionMNIST label space")
    pred = probs.argmax(axis=1)
    contingency = np.zeros((probs.shape[1], K_TRUE), dtype=np.int64)
    np.add.at(contingency, (pred, truth), 1)
    rows, cols = linear_sum_assignment(-contingency)
    matched = int(contingency[rows, cols].sum())
    fractions = np.bincount(pred, minlength=probs.shape[1]) / len(pred)
    return {
        "acc_hungarian": float(matched / len(truth)),
        "nmi": float(normalized_mutual_info_score(truth, pred)),
        "ari": float(adjusted_rand_score(truth, pred)),
        "active_clusters": int(np.count_nonzero(fractions)),
        "max_frac": float(fractions.max(initial=0.0)),
        "matched_cluster_pairs": int(len(rows)),
    }


def fixed_pair_metrics(y_true: np.ndarray, probabilities: np.ndarray, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed + 97)
    i = rng.integers(0, len(y_true), size=EVAL_PAIR_MAX)
    j = (i + rng.integers(1, len(y_true), size=EVAL_PAIR_MAX)) % len(y_true)
    targets = (np.asarray(y_true)[i] == np.asarray(y_true)[j]).astype(np.int64)
    scores = np.sum(probabilities[i] * probabilities[j], axis=1)
    return {
        "pair_auc": float(roc_auc_score(targets, scores)),
        "pair_ap": float(average_precision_score(targets, scores)),
    }
