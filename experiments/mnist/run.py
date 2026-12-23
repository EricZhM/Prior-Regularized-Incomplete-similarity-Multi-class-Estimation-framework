"""Fitted-rate, prior-weight, heterogeneous-reveal and calibration experiments."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from .balanced import balanced_indices, all_test_risk
from .common import atomic_csv, atomic_json
from .generation import fixed_eval_pairs, generate_graph, load_mnist
from .learner import Learner, LearnerConfig, images_to_tensor
from .evaluation import Evaluator
from utils.runtime import output_directory, save_final


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('datasets'))
    p.add_argument('--output', type=Path, default=Path('outputs/mnist_rates'))
    p.add_argument('--cache', type=Path, default=Path('outputs/mnist_cache'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--rho', type=float, default=0.2)
    p.add_argument('--mechanism', choices=['uniform', 'class_dependent', 'feature_dependent'], default='uniform')
    p.add_argument('--alpha', default='0.2', help='Fitted rate, p_z, or sqrt_rho.')
    p.add_argument('--lambda-pi', default='0', help='Nonnegative number or 5*alpha.')
    p.add_argument('--prior', choices=['empirical', 'uniform'], default='empirical')
    p.add_argument('--balanced', action='store_true')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--steps-per-epoch', type=int, default=200)
    p.add_argument('--pair-batch-size', type=int, default=512)
    p.add_argument('--prior-batch-size', type=int, default=1024)
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--eval-pairs', type=int, default=200000)
    p.add_argument('--eval-seed', type=int, default=20261218)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--eps', type=float, default=1e-8)
    args = p.parse_args()
    if args.balanced and (args.mechanism != 'uniform' or args.rho != 0.2):
        p.error('The balanced experiment uses uniform revealing with rho=0.2.')
    if not 0 < args.rho < 1 or args.pair_batch_size < 2 or args.pair_batch_size % 2:
        p.error('Require rho in (0,1) and an even pair batch size of at least two.')
    if min(args.epochs, args.steps_per_epoch, args.prior_batch_size, args.eval_batch_size, args.eval_pairs) <= 0:
        p.error('Training and evaluation sizes must be positive.')
    return args


def explicit_nonfinite(value):
    if isinstance(value, dict):
        return {key: explicit_nonfinite(x) for key, x in value.items()}
    if isinstance(value, (list, tuple)):
        return [explicit_nonfinite(x) for x in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return '+inf' if value == math.inf else '-inf' if value == -math.inf else 'NaN'
    return value


def run(args):
    output = output_directory(args.output)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    raw, labels, raw_test, test_labels = load_mnist(args.data_root)
    if args.balanced:
        train_indices = balanced_indices(labels, 20261221)
        test_indices = balanced_indices(test_labels, 20261222)
        raw, labels = raw[train_indices], labels[train_indices]
        raw_test, test_labels = raw_test[test_indices], test_labels[test_indices]
    graph, oracle, _ = generate_graph(args.cache / 'observations', raw, labels,
        args.mechanism, args.rho if args.mechanism == 'uniform' else None, args.seed)
    alpha = graph.density if args.alpha == 'p_z' else math.sqrt(args.rho) if args.alpha == 'sqrt_rho' else float(args.alpha)
    weight = 5 * alpha if args.lambda_pi == '5*alpha' else float(args.lambda_pi)
    if not 0 < alpha < 1 or weight < 0:
        raise ValueError('Require alpha in (0,1) and a nonnegative prior weight.')
    prior = None
    if weight:
        prior = oracle['empirical_true_prior'] if args.prior == 'empirical' else [0.1] * 10
    i, j, _ = fixed_eval_pairs(args.cache, len(raw_test), args.eval_pairs, args.eval_seed)
    evaluator = Evaluator(raw_test, test_labels, (i, j), args.mechanism,
                          args.rho if args.mechanism == 'uniform' else None,
                          oracle['reveal_rate_min'], args.eps)
    config = LearnerConfig(alpha_train=alpha, lambda_pi=weight, seed=args.seed,
                          pair_batch_size=args.pair_batch_size, prior_batch_size=args.prior_batch_size,
                          learning_rate=args.lr, epsilon=args.eps)
    learner = Learner(images_to_tensor(raw), graph, config, args.device, prior)
    test_images = images_to_tensor(raw_test)
    rows = []
    for epoch in range(args.epochs + 1):
        if epoch == 0:
            learner.model.train()
            training = learner.step(update=False)
        else:
            training = learner.train_epoch(args.steps_per_epoch)
        probabilities = learner.predict(test_images, args.eval_batch_size)
        metrics = evaluator.evaluate(probabilities, alpha)
        row = dict(epoch=epoch, alpha=alpha, lambda_pi=weight, **training, **metrics)
        rows.append(row)
        atomic_csv(output / 'epochs.csv', rows)
        print(f"epoch={epoch}/{args.epochs} ACC-H={metrics['acc_hungarian']:.6f} Active={metrics['active_classes']}", flush=True)
    if args.balanced:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            risks = {'ideal': all_test_risk(probabilities, test_labels, alpha, eps=None),
                     'pclip_1e-8': all_test_risk(probabilities, test_labels, alpha, eps=1e-8)}
        atomic_json(output / 'all_pairs_risk.json', explicit_nonfinite(risks))
    save_final(output, learner.model, args, rows[-1], learner.optimizer)


if __name__ == '__main__':
    run(parse_args())
