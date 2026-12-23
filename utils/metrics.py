from __future__ import annotations

from typing import Dict, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, average_precision_score, normalized_mutual_info_score, roc_auc_score


def clustering_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    pred = probabilities.argmax(axis=1)
    k = probabilities.shape[1]
    matrix = np.zeros((k, k), dtype=np.int64)
    for truth, guess in zip(y_true, pred):
        if truth < k:
            matrix[guess, truth] += 1
    rows, cols = linear_sum_assignment(matrix.max() - matrix)
    acc = matrix[rows, cols].sum() / max(len(y_true), 1)
    fractions = np.bincount(pred, minlength=k) / max(len(pred), 1)
    return {
        "acc_hungarian": float(acc),
        "nmi": float(normalized_mutual_info_score(y_true, pred)),
        "ari": float(adjusted_rand_score(y_true, pred)),
        "active_clusters": int(np.count_nonzero(fractions > 0)),
        "max_cluster_fraction": float(fractions.max(initial=0.0)),
    }


def prediction_diagnostics(probabilities: np.ndarray, eps: float = 1e-12) -> Dict[str, float | list[float]]:
    """Describe soft and hard prediction collapse without using labels.

    Entropies use natural logarithms.  A uniform-soft K-way solution has both
    entropies near log(K) and mean maximum probability near 1/K; a balanced
    hard partition instead has low instance entropy but high marginal entropy.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or len(probabilities) == 0:
        raise ValueError("probabilities must be a nonempty [n, K] array")
    safe = np.clip(probabilities, eps, 1.0)
    marginal = probabilities.mean(axis=0)
    hard = probabilities.argmax(axis=1)
    fractions = np.bincount(hard, minlength=probabilities.shape[1]) / len(hard)
    return {
        "mean_prediction": marginal.tolist(),
        "mean_instance_entropy": float(np.mean(-np.sum(safe * np.log(safe), axis=1))),
        "mean_max_probability": float(np.mean(probabilities.max(axis=1))),
        "marginal_entropy": float(-np.sum(np.clip(marginal, eps, 1.0) * np.log(np.clip(marginal, eps, 1.0)))),
        "active_clusters": int(np.count_nonzero(fractions)),
        "max_cluster_fraction": float(fractions.max(initial=0.0)),
    }


def pair_metrics(y_true: np.ndarray, probabilities: np.ndarray, max_pairs: int, seed: int) -> Dict[str, float]:
    if max_pairs <= 0 or len(y_true) < 2:
        return {}
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(y_true), size=max_pairs)
    j = (i + rng.integers(1, len(y_true), size=max_pairs)) % len(y_true)
    same = (y_true[i] == y_true[j]).astype(np.int64)
    q = np.sum(probabilities[i] * probabilities[j], axis=1)
    result = {
        "pair_auc": float(roc_auc_score(same, q)) if len(np.unique(same)) == 2 else float("nan"),
        "pair_ap": float(average_precision_score(same, q)) if same.any() else float("nan"),
    }
    result["q_same_minus_q_diff"] = float(q[same == 1].mean() - q[same == 0].mean()) if np.any(same == 1) and np.any(same == 0) else float("nan")
    return result
