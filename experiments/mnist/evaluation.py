"""Read-only diagnostics: labels/rates never flow back into optimization."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             normalized_mutual_info_score, roc_auc_score)
from .generation import normalized_pixels, reveal_probabilities

CALIBRATION_CONSTANT = math.log(2.) - .5


def mean_se(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None, None
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None


def oracle_difference(same, q, r, alpha):
    # No zero truncation: overestimated alpha can yield negative same-pair terms.
    return np.where(same, -r * np.log(q) + (1 - r) * (np.log1p(-alpha) - np.log1p(-alpha*q)),
                    -np.log1p(-alpha*q))


def uniform_excess(same, q, rho):
    return np.where(same, -rho*np.log(q) + (1-rho)*(np.log1p(-rho)-np.log1p(-rho*q)),
                    -np.log1p(-rho*q))


class Evaluator:
    def __init__(self, raw, labels, pairs, mechanism, rho_true, lower, epsilon):
        self.labels = np.asarray(labels)
        self.i, self.j = pairs
        self.same = labels[self.i] == labels[self.j]
        self.mechanism, self.rho_true, self.lower, self.epsilon = mechanism, rho_true, lower, epsilon
        self.pi = np.bincount(labels, minlength=10) / len(labels)
        self.pi_min = float(self.pi.min())
        self.r = np.zeros(len(self.i), dtype=np.float64)
        unit = normalized_pixels(raw) if mechanism == "feature_dependent" else None
        # Bounded memory for raw-pixel pair similarities.
        for start in range(0, len(self.i), 8192):
            stop = start + 8192
            self.r[start:stop] = reveal_probabilities(mechanism, rho_true, labels,
                                                       self.i[start:stop], self.j[start:stop], unit)

    def evaluate(self, probabilities, alpha):
        p = np.asarray(probabilities, dtype=np.float64)
        pred, k = p.argmax(1), p.shape[1]
        matrix = np.zeros((k, k), dtype=np.int64)
        np.add.at(matrix, (pred, self.labels), 1)
        rows, cols = linear_sum_assignment(-matrix)
        mapping = np.empty(k, dtype=int)
        mapping[rows] = cols
        mapped = mapping[pred]
        acc = float((mapped == self.labels).mean())
        marginal = p.mean(0)
        hard = np.bincount(pred, minlength=k) / len(pred)
        q = np.sum(p[self.i] * p[self.j], axis=1)
        q = np.clip(q, self.epsilon, 1.)
        same_mean, same_se = mean_se(q[self.same])
        diff_mean, diff_se = mean_se(q[~self.same])
        fraction, fraction_se = mean_se(self.same)
        difference = oracle_difference(self.same, q, self.r, alpha)
        risk, risk_se = mean_se(difference)
        out = dict(acc_hungarian=acc, nmi=float(normalized_mutual_info_score(self.labels, pred)),
                   ari=float(adjusted_rand_score(self.labels, pred)),
                   macro_f1=float(f1_score(self.labels, mapped, labels=np.arange(k), average="macro", zero_division=0)),
                   balanced_accuracy=float(balanced_accuracy_score(self.labels, mapped)),
                   classification_error=1-acc, active_classes=int(np.count_nonzero(hard)), max_frac=float(hard.max()),
                   prediction_entropy=float(-(p*np.log(np.maximum(p, self.epsilon))).sum(1).mean()),
                   marginal_entropy=float(-(marginal*np.log(np.maximum(marginal, self.epsilon))).sum()),
                   pair_auc=float(roc_auc_score(self.same, q)) if 0 < fraction < 1 else None,
                   pair_ap=float(average_precision_score(self.same, q)) if fraction > 0 else None,
                   mean_same_class_similarity=same_mean, mean_same_class_similarity_mc_se=same_se,
                   mean_different_class_similarity=diff_mean, mean_different_class_similarity_mc_se=diff_se,
                   similarity_gap=same_mean-diff_mean if same_mean is not None and diff_mean is not None else None,
                   oracle_relative_risk_difference=risk, oracle_relative_risk_difference_mc_se=risk_se,
                   eval_pair_count=len(q), eval_same_pair_fraction=fraction,
                   eval_same_pair_fraction_mc_se=fraction_se,
                   eval_pair_sampling="iid_uniform_unordered_with_replacement",
                   mc_se_scope="pair_sampling_conditional_on_fixed_test_set; excludes_test_set_uncertainty",
                   pi_min=self.pi_min, pi_min_source="empirical_test_labels_evaluation_only",
                   relational_excess_risk=None, relational_excess_risk_mc_se=None,
                   normalized_excess_risk=None, normalized_excess_risk_mc_se=None,
                   calibration_bound_raw=None, calibration_bound_clipped=None,
                   calibration_bound_mc_se=None, calibration_ratio=None,
                   calibration_ratio_denominator_small=None,
                   conservative_bound_applicable=bool(alpha <= self.lower and self.pi_min > 0),
                   conservative_reveal_rate=None, conservative_calibration_bound_raw=None,
                   conservative_calibration_bound_clipped=None, conservative_calibration_bound_mc_se=None)
        if self.mechanism == "uniform":
            rho = self.rho_true
            delta, se = mean_se(uniform_excess(self.same, q, rho))
            denominator = CALIBRATION_CONSTANT*rho*self.pi_min
            bound = delta / denominator if denominator > 0 else None
            tiny = abs(delta) <= 1e-12
            out.update(relational_excess_risk=delta, relational_excess_risk_mc_se=se,
                       normalized_excess_risk=delta/rho, normalized_excess_risk_mc_se=se/rho,
                       calibration_bound_raw=bound, calibration_bound_clipped=min(1., bound) if bound is not None else None,
                       calibration_bound_mc_se=se/denominator if denominator > 0 else None,
                       calibration_ratio=(1-acc)*rho*self.pi_min/delta if not tiny else None,
                       calibration_ratio_denominator_small=tiny)
        if out["conservative_bound_applicable"]:
            # d(r, alpha, 1, q) >= d(alpha, alpha, 1, q) for r >= alpha.
            denominator = CALIBRATION_CONSTANT*alpha*self.pi_min
            out.update(conservative_reveal_rate=alpha,
                       conservative_calibration_bound_raw=risk/denominator,
                       conservative_calibration_bound_clipped=min(1., risk/denominator),
                       conservative_calibration_bound_mc_se=risk_se/denominator)
        out.update({f"soft_marginal_{c}": float(marginal[c]) for c in range(k)})
        out.update({f"hard_fraction_{c}": float(hard[c]) for c in range(k)})
        out.update({f"hungarian_mapping_{c}": int(mapping[c]) for c in range(k)})
        return out
