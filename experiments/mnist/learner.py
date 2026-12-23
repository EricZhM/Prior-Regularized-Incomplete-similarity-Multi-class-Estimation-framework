"""Training boundary: no labels, generation mechanism, oracle data or true rate.

An authorized aggregate prior may be supplied explicitly. None is supplied to
Observed-Density PRIME. Evaluation callbacks and metadata are kept outside.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
import numpy as np
import torch
from methods.objectives import permutation_invariant_prior_kl
from models.backbones import build_model
from .common import stream_seed
from .observed import RSPSSampler


@dataclass(frozen=True)
class LearnerConfig:
    alpha_train: float
    lambda_pi: float
    seed: int
    pair_batch_size: int = 512
    prior_batch_size: int = 1024
    learning_rate: float = .001
    weight_decay: float = 0.
    epsilon: float = 1e-8
    num_classes: int = 10


def relation_loss(q, alpha_train, density, epsilon):
    if not 0 < alpha_train < 1:
        raise ValueError("alpha_train must be explicit and in (0,1)")
    q = q.clamp(min=epsilon, max=1.)
    half = len(q) // 2
    positive = -math.log(alpha_train) - q[:half].log().mean()
    unrevealed = -torch.log1p(-alpha_train * q[half:]).mean()
    return density * positive + (1 - density) * unrevealed, positive, unrevealed


def images_to_tensor(raw):
    # Same MNIST transform as datasets.vision, vectorized without dataset labels.
    return (torch.from_numpy(raw.copy()).float().unsqueeze(1).div_(255.) - .1307) / .3081


class Learner:
    def __init__(self, images, graph, config, device, prior=None):
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Neural-network training requires local CUDA; no CPU fallback")
        if config.lambda_pi == 0 and prior is not None:
            raise ValueError("Inactive prior must not be supplied to learner")
        if config.lambda_pi > 0 and prior is None:
            raise ValueError("Active prior requires an explicit vector")
        self.config, self.images, self.graph = config, images, graph
        self.device = torch.device(device)
        init_seed = stream_seed(config.seed, "model_initialization")
        torch.manual_seed(init_seed)
        torch.cuda.manual_seed_all(init_seed)
        self.model = build_model("mnist", config.num_classes, "auto").to(self.device)
        h = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            h.update(name.encode())
            h.update(tensor.detach().cpu().numpy().tobytes())
        self.initial_fingerprint = h.hexdigest()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate,
                                          weight_decay=config.weight_decay)
        self.sampler = RSPSSampler(graph, config.pair_batch_size, stream_seed(config.seed, "training_pairs"))
        self.prior_rng = np.random.default_rng(stream_seed(config.seed, "prior_batches"))
        self.prior = None if prior is None else torch.as_tensor(prior, dtype=torch.float32, device=device)
        # Diagnostic RNGs never consume the optimization streams.
        self.diagnostic_sampler = RSPSSampler(graph, config.pair_batch_size,
                                              stream_seed(config.seed, "initial_diagnostic_pairs"))
        self.diagnostic_prior_rng = np.random.default_rng(stream_seed(config.seed, "initial_diagnostic_prior"))

    def step(self, update=True):
        cfg = self.config
        sampler = self.sampler if update else self.diagnostic_sampler
        prior_rng = self.prior_rng if update else self.diagnostic_prior_rng
        i, j = sampler.sample()
        pi = torch.softmax(self.model(self.images[i].to(self.device)), 1)
        pj = torch.softmax(self.model(self.images[j].to(self.device)), 1)
        relational, positive, unrevealed = relation_loss((pi * pj).sum(1), cfg.alpha_train,
                                                         self.graph.density, cfg.epsilon)
        prior_loss = relational.new_zeros(())
        if self.prior is not None:
            indices = prior_rng.integers(len(self.images), size=cfg.prior_batch_size)
            prior_probs = torch.softmax(self.model(self.images[indices].to(self.device)), 1)
            prior_loss = permutation_invariant_prior_kl(self.prior, prior_probs.mean(0), cfg.epsilon)
        total = relational + cfg.lambda_pi * prior_loss
        self.optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        total.backward()
        gradient = torch.sqrt(sum(p.grad.detach().square().sum() for p in self.model.parameters() if p.grad is not None))
        if not torch.isfinite(gradient):
            raise FloatingPointError("Nonfinite gradient norm")
        if update:
            self.optimizer.step()
        values = torch.stack([total.detach(), relational.detach(), positive.detach(), unrevealed.detach(),
                              prior_loss.detach(), cfg.lambda_pi * prior_loss.detach(), gradient]).cpu().tolist()
        return dict(zip(("total_loss", "relational_loss", "positive_stratum_loss", "unrevealed_stratum_loss",
                         "prior_loss", "weighted_prior_loss", "gradient_norm"), values))

    def train_epoch(self, steps, heartbeat=None):
        self.model.train()
        sums = {}
        for step in range(steps):
            row = self.step()
            for k, v in row.items():
                sums[k] = sums.get(k, 0.) + v
            if heartbeat is not None:
                heartbeat(step + 1)
        return {k: v / steps for k, v in sums.items()}

    @torch.inference_mode()
    def predict(self, images, batch_size):
        self.model.eval()
        probabilities = [torch.softmax(self.model(images[i:i+batch_size].to(self.device)), 1).cpu().numpy()
                         for i in range(0, len(images), batch_size)]
        return np.concatenate(probabilities)

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    pairs_rng=self.sampler.rng.bit_generator.state,
                    prior_rng=self.prior_rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.sampler.rng.bit_generator.state = state["pairs_rng"]
        self.prior_rng.bit_generator.state = state["prior_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
