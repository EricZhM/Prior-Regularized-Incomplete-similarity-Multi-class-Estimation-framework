"""PRIME on natural fungi links and controlled DeepFashion relations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import fashion, fashion_pixels, fungi
from .evaluation import evaluate_test, _test_metrics
from .finetune import (FineTuneProtocol, prepare_pixel_cache, predict_images,
                      _sample_step, exact_microbatch_step, set_seed, _cluster_diagnostics)
from .fungi_model import initialize_finetune_model as fungi_model
from .fashion_model import initialize_finetune_model as fashion_model
from .relations import build_natural_relations, RevealStratifiedPairSampler
from .io_utils import atomic_json
from utils.runtime import choose_device, output_directory, save_final
from experiments.mnist.common import atomic_csv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['fungi', 'deepfashion'], required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--data-archive', type=Path)
    p.add_argument('--output', type=Path, default=Path('outputs/real'))
    p.add_argument('--cache', type=Path, default=Path('outputs/real_cache'))
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--method', choices=['prime', 'prime_no_prior'], default='prime')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--steps-per-epoch', type=int, default=200)
    p.add_argument('--prior-batch-size', type=int, default=1024)
    p.add_argument('--image-micro-batch-size', type=int, default=64)
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    if min(args.epochs, args.steps_per_epoch, args.prior_batch_size, args.image_micro_batch_size, args.eval_batch_size) <= 0:
        p.error('Batch sizes and training budgets must be positive.')
    return args


def prepare(args):
    cache = args.cache / args.dataset
    if args.dataset == 'fungi':
        split = Path(__file__).resolve().parents[2] / 'data' / 'fungi_split'
        train = fungi.load_manifest(split / 'train.csv', 'train')
        test = fungi.load_manifest(split / 'test.csv', 'test')
        relations = build_natural_relations(train.observation_id)
        paths = fungi.materialize_images((train, test), args.data_root, args.data_archive, cache)
        train_pixels, _ = prepare_pixel_cache(train, paths, cache / 'pixels')
        test_pixels, _ = prepare_pixel_cache(test, paths, cache / 'pixels')
    else:
        base = cache / 'product_split'
        controlled = cache / 'controlled'
        fashion.prepare_dataset(args.data_root, base, seed=1)
        fashion.prepare_dense50(base, controlled, target_degree=50, seed=1)
        train = fashion.load_prepared_manifest(controlled / 'train_manifest.csv', 'train')
        test = fashion.load_prepared_manifest(controlled / 'test_manifest.csv', 'test')
        relations = fashion_pixels.load_relations(controlled / 'revealed_relations.npz', train)
        train_pixels, _ = fashion_pixels.prepare_pixel_cache(train, cache / 'pixels', args.data_root)
        test_pixels, _ = fashion_pixels.prepare_pixel_cache(test, cache / 'pixels', args.data_root)
    counts = np.bincount(train.labels_evaluation_only).astype(np.int64)
    pi = counts.astype(np.float64) / len(train)
    n_same = int(np.sum(counts * (counts - 1) // 2))
    return train, test, train_pixels, test_pixels, relations, pi, n_same


def run(args):
    train, test, train_pixels, test_pixels, relations, pi_np, n_same = prepare(args)
    if args.prepare_only:
        print(f'Prepared {len(train)} train images, {len(test)} test images and {relations.num_edges} relations.')
        return
    output = output_directory(args.output)
    device = choose_device(args.device)
    set_seed(args.seed)
    model = (fungi_model(args.seed, pretrained=True) if args.dataset == 'fungi'
             else fashion_model(len(pi_np), args.seed, pretrained=True)).to(device)
    protocol = FineTuneProtocol(epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
        prior_batch_size=args.prior_batch_size, image_micro_batch_size=args.image_micro_batch_size,
        eval_batch_size=args.eval_batch_size, amp=args.amp)
    optimizer = torch.optim.Adam([
        {'params': model.backbone.parameters(), 'lr': protocol.backbone_lr},
        {'params': model.head.parameters(), 'lr': protocol.head_lr},
    ])
    scaler = torch.amp.GradScaler('cuda', enabled=protocol.amp)
    pi = torch.as_tensor(pi_np, dtype=torch.float32, device=device)
    rho_model = relations.num_edges / n_same
    lambda_pi = 5.0 * rho_model if args.method == 'prime' else 0.0
    p_same = n_same / relations.total_pairs
    sampler = RevealStratifiedPairSampler(len(train), relations, 256, 256, args.seed + 17)
    prior_rng = np.random.default_rng(args.seed + 29)
    packing_rng = np.random.default_rng(args.seed + 31)
    rows = []
    for epoch in range(1, args.epochs + 1):
        sums = {}
        for _ in range(args.steps_per_epoch):
            sample = _sample_step(args.method, relations, sampler, prior_rng, protocol.prior_batch_size)
            diagnostics = exact_microbatch_step(model, optimizer, scaler, args.method,
                train_pixels, sample, pi, p_same, rho_model, lambda_pi, relations.w_plus,
                protocol, device, packing_rng)
            for key, value in diagnostics.items():
                sums[key] = sums.get(key, 0.0) + float(value)
        train_probs = predict_images(model, train_pixels, device, protocol.eval_batch_size, protocol.amp)
        train_metrics = _cluster_diagnostics(train.labels_evaluation_only, train_probs)
        row = dict(epoch=epoch, **{key: value / args.steps_per_epoch for key, value in sums.items()},
                   **{f'train_{key}': value for key, value in train_metrics.items()})
        rows.append(row)
        atomic_csv(output / 'epochs.csv', rows)
        print(f"epoch={epoch}/{args.epochs} loss={row['loss_total']:.6f}", flush=True)
    probs = predict_images(model, test_pixels, device, protocol.eval_batch_size, protocol.amp)
    if args.dataset == 'fungi':
        metrics, _ = evaluate_test(test.labels_evaluation_only, probs)
    else:
        metrics = _test_metrics(test.labels_evaluation_only, probs)
    metrics.update(rho_model=rho_model, lambda_pi=lambda_pi, seed=args.seed, epoch=args.epochs)
    save_final(output, model, args, metrics, optimizer)


if __name__ == '__main__':
    run(parse_args())
