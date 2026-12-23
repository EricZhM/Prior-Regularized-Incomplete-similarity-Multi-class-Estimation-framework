from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _clip_probability(values: torch.Tensor, eps: float) -> torch.Tensor:
    """Clip probabilities to representable open-interval bounds.

    In float32, ``1 - 1e-8`` rounds back to exactly 1.0.  Using that nominal
    bound permits log(1-p) to become infinite for saturated predictions.  The
    dtype epsilon is therefore the minimum effective clipping value.
    """
    effective_eps = max(float(eps), float(torch.finfo(values.dtype).eps))
    if effective_eps >= 0.5:
        raise ValueError("Probability clipping epsilon must be below 0.5")
    return values.clamp(effective_eps, 1.0 - effective_eps)


def _q(probs_i: torch.Tensor, probs_j: torch.Tensor, eps: float) -> torch.Tensor:
    return _clip_probability((probs_i * probs_j).sum(dim=1), eps)


def permutation_invariant_prior_kl(pi: torch.Tensor, marginal: torch.Tensor, eps: float) -> torch.Tensor:
    """Manuscript Eq. (4): min_P KL(pi || P smoothed(marginal))."""
    smooth = (marginal + eps) / (1.0 + marginal.numel() * eps)
    cost = -(pi[:, None] * torch.log(smooth[None, :])).detach().cpu().numpy()
    rows, cols = linear_sum_assignment(cost)
    if not np.array_equal(rows, np.arange(len(rows))):
        order = np.argsort(rows)
        cols = cols[order]
    matched = smooth[torch.as_tensor(cols, device=smooth.device)]
    return torch.sum(pi * (torch.log(pi.clamp_min(eps)) - torch.log(matched)))


@dataclass
class PairObjective:
    method: str
    rho: float
    eps: float
    lambda_pi: float
    prior_scale_mode: str = "fixed"
    lambda_ref: float = 1.0
    rho_ref: float = 0.2
    rho_floor: float = 1e-8

    @property
    def uses_prior(self) -> bool:
        return self.method in {"prime", "prime_ent"}

    @property
    def lambda_eff(self) -> float:
        """Coefficient multiplying ``L_prior`` in the selected objective.

        ``rho`` is P(Z=1 | true same class).  It is intentionally unrelated
        to ``alpha=P(Z=1)``, which is used only by the stratified pair-risk
        estimator.  Fixed mode exactly preserves the original PRIME objective.
        """
        if not self.uses_prior:
            return 0.0
        if self.prior_scale_mode == "fixed":
            return float(self.lambda_pi)
        if self.prior_scale_mode in {"rho", "rho_scaled"}:
            return float(self.lambda_ref * self.rho / self.rho_ref)
        if self.prior_scale_mode == "loss_normalized":
            return float(self.lambda_ref / self.rho_ref)
        raise ValueError(f"Unsupported prior scale mode {self.prior_scale_mode}")

    @property
    def pair_loss_multiplier(self) -> float:
        """Multiplier on L_IS; only the diagnostic normalized mode changes it."""
        if self.uses_prior and self.prior_scale_mode == "loss_normalized":
            return float(1.0 / max(self.rho, self.rho_floor))
        return 1.0

    def loss_tensors(
        self, probs_i: torch.Tensor, probs_j: torch.Tensor, z: torch.Tensor,
        prior_probs: Optional[torch.Tensor] = None, prior_pi: Optional[torch.Tensor] = None,
        empirical_positive_rate: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return total, incomplete-similarity, and prior losses as tensors.

        Keeping the two components attached to the graph permits diagnostic
        ``autograd.grad`` calls without performing a second stochastic forward.
        """
        if self.method in {"prime_no_prior", "prime", "prime_ent"}:
            similarity = _q(probs_i, probs_j, self.eps)
            observed = self.rho * similarity
            observed = _clip_probability(observed, self.eps)
            per_pair_loss = -(z * observed.log() + (1.0 - z) * (1.0 - observed).log())
        else:
            raise ValueError(f"Unsupported pair method {self.method}")
        if empirical_positive_rate is None:
            pair_loss = per_pair_loss.mean()
        else:
            alpha = float(empirical_positive_rate)
            positive_mask, zero_mask = z == 1, z == 0
            if not 0.0 <= alpha <= 1.0 or not positive_mask.any() or not zero_mask.any():
                raise ValueError("Importance weighting needs alpha in [0,1] and both sampled strata")
            pair_loss = alpha * per_pair_loss[positive_mask].mean() + (1.0 - alpha) * per_pair_loss[zero_mask].mean()
        prior_loss = pair_loss.new_zeros(())
        if self.uses_prior:
            if prior_probs is None or prior_pi is None:
                raise AssertionError("PRIME alone requires aggregate prior inputs")
            prior_loss = permutation_invariant_prior_kl(prior_pi, prior_probs.mean(0), self.eps)
        total = self.pair_loss_multiplier * pair_loss + self.lambda_eff * prior_loss
        return total, pair_loss, prior_loss

    def __call__(
        self, probs_i: torch.Tensor, probs_j: torch.Tensor, z: torch.Tensor,
        prior_probs: Optional[torch.Tensor] = None, prior_pi: Optional[torch.Tensor] = None,
        empirical_positive_rate: Optional[float] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        total, pair_loss, prior_loss = self.loss_tensors(
            probs_i, probs_j, z, prior_probs, prior_pi, empirical_positive_rate,
        )
        return total, {
            "loss_pair": float(pair_loss.detach()),
            "loss_prior": float(prior_loss.detach()),
        }


def build_pair_objective(
    method: str, rho: float, eps: float, lambda_pi: float,
    prior_scale_mode: str = "fixed", lambda_ref: float = 1.0,
    rho_ref: float = 0.2, rho_floor: float = 1e-8,
) -> PairObjective:
    if method not in {"prime_no_prior", "prime", "prime_ent"}:
        raise ValueError(method)
    if prior_scale_mode not in {"fixed", "rho", "rho_scaled", "loss_normalized"}:
        raise ValueError(prior_scale_mode)
    if rho_ref <= 0 or rho_floor <= 0:
        raise ValueError("rho_ref and rho_floor must be positive")
    return PairObjective(
        method, rho, eps, lambda_pi,
        prior_scale_mode, lambda_ref, rho_ref, rho_floor,
    )
