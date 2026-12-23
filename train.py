"""PRIME training on the five controlled image datasets."""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['mnist', 'fashionmnist', 'kmnist', 'cifar10', 'stl10'], default='mnist')
    parser.add_argument('--experiment', choices=['main', 'sparse', 'size', 'prior', 'longtail', 'classes', 'nonuniform', 'nonuniform_ablation'], default='main')
    parser.add_argument('--method', choices=['prime', 'prime_ent', 'prime_no_prior'], default='prime')
    parser.add_argument('--data-root', type=Path, default=Path('datasets'))
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('outputs/train'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rho', type=float, default=0.2)
    parser.add_argument('--alpha', type=float, default=None, help='Fitted rate; defaults to the true/effective reveal rate.')
    parser.add_argument('--estimate-alpha', action='store_true')
    parser.add_argument('--estimate-pairs', type=int, default=100000)
    parser.add_argument('--estimation-sampling', choices=['natural', 'enriched'], default='natural')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--steps-per-epoch', type=int, default=200)
    parser.add_argument('--pair-batch-size', type=int, default=512)
    parser.add_argument('--prior-batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--lambda-pi', type=float, default=None)
    parser.add_argument('--lambda-ent', type=float, default=0.05)
    parser.add_argument('--prior-scale-mode', choices=['fixed', 'rho_scaled'], default=None)
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--eval-pair-max', type=int, default=10000)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--max-train', type=int)
    parser.add_argument('--max-test', type=int)
    parser.add_argument('--pair-sampling', choices=['uniform', 'enriched_50'], default=None)
    parser.add_argument('--same-pair-prob', type=float, default=0.5)
    parser.add_argument('--prior', choices=['empirical', 'uniform', 'perturbed'], default='empirical')
    parser.add_argument('--prior-strength', type=float, default=0.2)
    parser.add_argument('--head-count', type=int, default=5000)
    parser.add_argument('--d-plus', type=float, default=0.5)
    parser.add_argument('--instances', type=int, default=10000)
    parser.add_argument('--relations', type=int, default=5000)
    parser.add_argument('--nested-max-relations', type=int, default=15000)
    parser.add_argument('--num-classes', type=int, default=10)
    parser.add_argument('--mechanism', choices=['clean', 'class_dependent', 'feature_dependent', 'incorrect_reveals'], default='class_dependent')
    parser.add_argument('--class-low-rate', type=float, default=0.05)
    parser.add_argument('--class-high-rate', type=float, default=0.35)
    parser.add_argument('--feature-delta', type=float, default=1.0)
    parser.add_argument('--noise-rate', type=float, default=0.05)
    args = parser.parse_args()
    for key in ('epochs', 'steps_per_epoch', 'pair_batch_size', 'prior_batch_size', 'eval_every', 'eval_batch_size', 'eval_pair_max'):
        if getattr(args, key) <= 0:
            parser.error(f'{key} must be positive')
    if not 0 < args.rho <= 1 or (args.alpha is not None and not 0 < args.alpha <= 1):
        parser.error('rho and alpha must lie in (0, 1]')
    if args.lambda_pi is not None and args.lambda_pi < 0:
        parser.error('lambda-pi must be nonnegative')
    if args.experiment in {'prior', 'longtail'} and args.dataset != 'mnist':
        parser.error('prior and longtail experiments use MNIST')
    if args.experiment in {'size', 'classes'} and args.dataset != 'fashionmnist':
        parser.error('size and classes experiments use FashionMNIST')
    if args.experiment.startswith('nonuniform') and args.dataset not in {'fashionmnist', 'cifar10'}:
        parser.error('nonuniform experiments use FashionMNIST or CIFAR-10')
    if args.experiment != 'classes' and args.num_classes != 10:
        parser.error('num-classes applies to the classes experiment')
    if args.experiment == 'classes' and args.method != 'prime_no_prior' and args.prior != 'uniform':
        parser.error('class-count experiments with a prior require --prior uniform')
    if args.estimate_alpha and (args.alpha is not None or args.experiment != 'main'):
        parser.error('estimate-alpha applies to main and cannot be combined with alpha')
    if args.estimate_pairs <= 0:
        parser.error('estimate-pairs must be positive')
    return args


if __name__ == '__main__':
    from experiments.standard import run
    run(parse_args())
