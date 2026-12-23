from __future__ import annotations
from typing import Any
import numpy as np
from utils.metrics import clustering_metrics
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, average_precision_score, balanced_accuracy_score, f1_score, normalized_mutual_info_score, roc_auc_score
from .constants import K
def hungarian_alignment(y_true: np.ndarray, raw_pred: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluation-only predicted-cluster -> true-label mapping."""
    confusion = np.zeros((k, k), dtype=np.int64)
    np.add.at(confusion, (raw_pred, y_true), 1)
    rows, cols = linear_sum_assignment(confusion.max() - confusion)
    mapping = np.arange(k, dtype=np.int64)
    mapping[rows] = cols
    return mapping[raw_pred], mapping


def all_pair_scores(
    labels: np.ndarray, probabilities: np.ndarray, block_size: int = 65_536,
) -> tuple[float, float]:
    """Evaluate every unordered test pair without constructing a dense q matrix."""
    n = len(labels)
    first, second = np.triu_indices(n, k=1)
    truth = (labels[first] == labels[second]).astype(np.uint8)
    scores = np.empty(len(first), dtype=np.float32)
    for start in range(0, len(first), block_size):
        stop = min(start + block_size, len(first))
        scores[start:stop] = np.sum(probabilities[first[start:stop]] * probabilities[second[start:stop]], axis=1)
    return float(roc_auc_score(truth, scores)), float(average_precision_score(truth, scores))


def evaluate_test(labels: np.ndarray, probabilities: np.ndarray) -> tuple[dict[str, float | int], np.ndarray]:
    raw = probabilities.argmax(axis=1).astype(np.int64)
    aligned, mapping = hungarian_alignment(labels, raw, probabilities.shape[1])
    reused = clustering_metrics(labels, probabilities)
    if not np.isclose(reused["acc_hungarian"], np.mean(aligned == labels)):
        raise AssertionError("E7 alignment disagrees with the established PRIME Hungarian evaluation")
    fractions = np.bincount(raw, minlength=probabilities.shape[1]) / len(raw)
    auc, ap = all_pair_scores(labels, probabilities)
    metrics: dict[str, float | int] = {
        "ACC_Hungarian": 100.0 * float(reused["acc_hungarian"]),
        "NMI": float(reused["nmi"]),
        "ARI": float(reused["ari"]),
        "Macro_F1": 100.0 * float(f1_score(labels, aligned, average="macro", labels=np.arange(probabilities.shape[1]), zero_division=0)),
        "Balanced_Accuracy": 100.0 * float(balanced_accuracy_score(labels, aligned)),
        "Pair_AUC": auc, "Pair_AP": ap,
        "Active_clusters": int(np.count_nonzero(fractions)),
        "MaxFrac": float(fractions.max(initial=0.0)),
    }
    return metrics, mapping


def training_diagnostics(
    labels: np.ndarray, probabilities: np.ndarray, degree: np.ndarray, mapping: np.ndarray,
) -> dict[str, Any]:
    raw = probabilities.argmax(axis=1).astype(np.int64)
    aligned = mapping[raw]
    zero = degree == 0
    recalls = []
    for label in range(probabilities.shape[1]):
        selected = labels == label
        recalls.append(float(np.mean(aligned[selected] == label)) if selected.any() else float("nan"))
    return {
        "Zero_degree_train_ACC": 100.0 * float(np.mean(aligned[zero] == labels[zero])),
        "Nonzero_degree_train_ACC": 100.0 * float(np.mean(aligned[~zero] == labels[~zero])),
        "Per_class_recall": recalls,
        "Predicted_marginal": probabilities.mean(axis=0).tolist(),
    }
def _test_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    raw = probabilities.argmax(1).astype(np.int64)
    aligned, _ = hungarian_alignment(labels, raw, probabilities.shape[1])
    fractions = np.bincount(raw, minlength=probabilities.shape[1]) / len(raw)
    pair_auc, pair_ap = all_pair_scores(labels, probabilities)
    return {
        "ACC_Hungarian": 100.0 * float(np.mean(aligned == labels)),
        "NMI": float(normalized_mutual_info_score(labels, raw)),
        "ARI": float(adjusted_rand_score(labels, raw)),
        "Macro_F1": 100.0 * float(f1_score(labels, aligned, average="macro", labels=np.arange(probabilities.shape[1]), zero_division=0)),
        "Balanced_Accuracy": 100.0 * float(balanced_accuracy_score(labels, aligned)),
        "Pair_AUC": pair_auc,
        "Pair_AP": pair_ap,
        "Active_clusters": int(np.unique(raw).size),
        "MaxFrac": float(fractions.max()),
    }
