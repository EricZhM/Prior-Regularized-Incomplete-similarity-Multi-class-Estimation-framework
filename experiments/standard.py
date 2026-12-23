"""Shared PRIME loop extracted from the controlled-data experiments."""
from __future__ import annotations

import os
import argparse
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import Subset

from data import load_dataset_bundle
from data.controlled import (make_longtail_bundle, make_nested_relations, perturb_prior,
                            rectangular_clustering_metrics, training_metrics, aligned_prior_kl)
from data.enriched import ENRICHED_PROTOCOL_VERSION, UNIFORM_PROTOCOL_VERSION, EnrichedPairSampler
from data.nonuniform import (CleanReveal, ClassDependentReveal, FeatureDependentReveal,
                             IncorrectReveal, build_offline_pair_schedule, extract_raw_pixels)
from methods import build_pair_objective
from models import build_model
from utils.metrics import clustering_metrics, pair_metrics, prediction_diagnostics
from utils.pair_sampling import UniformPairSampler, StratifiedPairSampler
from utils.reveal_process import FixedRevealProcess, generate_sparse_relation_set
from utils.runtime import choose_device, fetch, output_directory, predict, save_final, set_seed
from experiments.mnist.common import atomic_csv


def run(args):
    output = output_directory(args.output)
    device = choose_device(args.device)
    if args.experiment == 'nonuniform_ablation':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    set_seed(args.seed)
    if args.experiment == 'longtail':
        bundle, _ = make_longtail_bundle(args, args.seed, output / 'indices')
    else:
        bundle = load_dataset_bundle(args.dataset, args.data_root, args.seed, args.download,
                                     args.max_train, args.max_test, 32)
    labels = bundle.train_labels_for_supervision_only
    schedule = None
    prior_schedule = None
    degree = None
    positive_rate = None
    likelihood_rho = args.rho if args.alpha is None else args.alpha
    if args.estimate_alpha:
        from methods.rate import estimate_rho_model
        counts = np.bincount(labels, minlength=10).astype(np.float64)
        rate_args = argparse.Namespace(rho_model_mode='estimated', rho=args.rho,
            rho_estimate_pairs=args.estimate_pairs, pair_sampling=args.estimation_sampling,
            pair_batch_size=args.pair_batch_size, same_pair_prob=args.same_pair_prob)
        likelihood_rho = estimate_rho_model(rate_args, torch.as_tensor(labels),
            [np.flatnonzero(labels == k) for k in range(10)], counts / counts.sum(), device)
    sampling = args.pair_sampling or ('uniform' if args.experiment in {'main', 'sparse', 'size'} else 'enriched_50')
    if args.experiment == 'size':
        if args.instances > len(bundle.train) or args.relations > args.nested_max_relations:
            raise ValueError('Requested size or nested relation budget is invalid')
        indices = np.random.default_rng(args.seed).permutation(len(bundle.train))[:args.instances].astype(np.int64)
        labels = labels[indices]
        bundle = replace(bundle, train=Subset(bundle.train, indices.tolist()),
                         train_eval=Subset(bundle.train_eval, indices.tolist()),
                         train_labels_for_supervision_only=labels)
        reveal, _, degree = make_nested_relations(labels, [args.relations, args.nested_max_relations], args.seed)[args.relations]
        sampler = StratifiedPairSampler(reveal, args.pair_batch_size, 0.5, args.seed + 17)
        likelihood_rho = reveal.rho
        positive_rate = reveal.alpha
    elif args.experiment == 'sparse':
        reveal = generate_sparse_relation_set(labels, args.d_plus, args.seed)
        sampler = StratifiedPairSampler(reveal, args.pair_batch_size, 0.5, args.seed + 17)
        likelihood_rho = reveal.rho
        positive_rate = reveal.alpha
    elif args.experiment.startswith('nonuniform'):
        protocol_version = ENRICHED_PROTOCOL_VERSION if sampling == 'enriched_50' else UNIFORM_PROTOCOL_VERSION
        namespace = f"{args.dataset}:train:{'e6' if args.experiment == 'nonuniform_ablation' else 'e2'}:{protocol_version}"
        if args.mechanism == 'class_dependent':
            reveal = ClassDependentReveal(labels, 10, args.rho, args.class_low_rate,
                                          args.class_high_rate, args.seed + 11, namespace)
        elif args.mechanism == 'feature_dependent':
            reveal = FeatureDependentReveal(labels, extract_raw_pixels(bundle), 10, args.rho,
                                            args.feature_delta, args.seed + 11, namespace)
        elif args.mechanism == 'incorrect_reveals':
            reveal = IncorrectReveal(labels, 10, args.rho, args.noise_rate, args.seed + 11,
                                     namespace, candidate_same_fraction=0.5)
        else:
            reveal = CleanReveal(labels, args.rho, args.seed + 11, namespace)
        schedule = build_offline_pair_schedule(len(labels), args.pair_batch_size,
                    args.epochs * args.steps_per_epoch, args.seed + 17, reveal, 10, sampling)
        if args.experiment == 'nonuniform_ablation':
            prior_schedule = np.random.default_rng(args.seed + 29).integers(
                0, len(labels), size=(args.epochs * args.steps_per_epoch, args.prior_batch_size), dtype=np.int32)
    else:
        reveal = FixedRevealProcess(labels, args.rho, args.seed, f'{args.dataset}:train')
        if sampling == 'enriched_50':
            sampler = EnrichedPairSampler(labels, args.pair_batch_size, args.seed + 17, reveal)
        else:
            sampler = UniformPairSampler(len(labels), args.pair_batch_size, args.seed + 17, reveal)
    set_seed(args.seed)
    model = build_model(args.dataset, args.num_classes, 'auto').to(device)
    if args.experiment in {'main', 'sparse', 'prior', 'longtail'}:
        encoder_parameters = list(model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder_parameters}
        other_parameters = [p for p in model.parameters() if id(p) not in encoder_ids]
        optimizer = torch.optim.Adam([{'params': encoder_parameters, 'lr': args.lr},
                                      {'params': other_parameters, 'lr': args.lr}],
                                     lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scale_mode = args.prior_scale_mode or ('rho_scaled' if args.experiment in {'sparse', 'size'} else 'fixed')
    weight = args.lambda_pi if args.lambda_pi is not None else (5 * args.rho if args.experiment.startswith('nonuniform') else 1.0)
    # The paired nonuniform ablation retains the prior forward in both arms.
    method = args.method
    if args.experiment == 'nonuniform_ablation' and method == 'prime_no_prior':
        method, weight, scale_mode = 'prime', 0.0, 'fixed'
    objective = build_pair_objective(method, likelihood_rho, args.eps, weight,
                                     prior_scale_mode=scale_mode, lambda_ref=weight)
    counts = np.bincount(labels, minlength=10).astype(np.float64)
    target = counts / counts.sum()
    if args.prior == 'uniform':
        target = np.full(args.num_classes, 1.0 / args.num_classes, dtype=np.float64)
    elif args.prior == 'perturbed':
        target, _ = perturb_prior(target, args.prior_strength, args.seed)
    prior = torch.as_tensor(target, dtype=torch.float32, device=device)
    prior_rng = np.random.default_rng(args.seed + 29)
    rows = []
    position = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {'loss_pair': 0., 'loss_prior': 0., 'loss_entropy': 0., 'loss_total': 0.}
        for _ in range(args.steps_per_epoch):
            if schedule is None:
                pair = sampler.sample()
                pair_i, pair_j, z_values = pair.i, pair.j, pair.z
            else:
                pair_i, pair_j, z_values = schedule.batch(position)
            probs_i = torch.softmax(model(fetch(bundle.train, pair_i, device)), dim=1)
            probs_j = torch.softmax(model(fetch(bundle.train, pair_j, device)), dim=1)
            prior_probs = None
            if objective.uses_prior:
                idx = prior_rng.integers(0, len(bundle.train), size=args.prior_batch_size) if prior_schedule is None else prior_schedule[position]
                prior_probs = torch.softmax(model(fetch(bundle.train, idx, device)), dim=1)
            position += 1
            z = torch.as_tensor(z_values, dtype=torch.float32, device=device)
            loss, pair_loss, prior_loss = objective.loss_tensors(
                probs_i, probs_j, z, prior_probs, prior, empirical_positive_rate=positive_rate)
            entropy_loss = pair_loss.new_zeros(())
            if args.method == 'prime_ent':
                safe_prior_probs = prior_probs.clamp_min(args.eps)
                entropy_loss = -(prior_probs * safe_prior_probs.log()).sum(dim=1).mean()
                loss = loss + args.lambda_ent * entropy_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Nonfinite training loss or gradient')
            optimizer.step()
            for key, value in zip(sums, (pair_loss, prior_loss, entropy_loss, loss)):
                sums[key] += float(value.detach())
        row = {'epoch': epoch, **{key: value / args.steps_per_epoch for key, value in sums.items()}}
        # These experiment families originally evaluate only after the final epoch.
        final_only = args.experiment in {'prior', 'longtail', 'nonuniform', 'nonuniform_ablation', 'size'}
        if epoch == args.epochs or (not final_only and epoch % args.eval_every == 0):
            probabilities, y = predict(model, bundle.test, device, args.eval_batch_size)
            row.update(rectangular_clustering_metrics(y, probabilities) if args.experiment == 'classes' else clustering_metrics(y, probabilities))
        rows.append(row)
        atomic_csv(output / 'epochs.csv', rows)
        print(f"epoch={epoch}/{args.epochs} loss={row['loss_total']:.6f}", flush=True)
    metrics = rectangular_clustering_metrics(y, probabilities) if args.experiment == 'classes' else clustering_metrics(y, probabilities)
    metrics.update(pair_metrics(y, probabilities, args.eval_pair_max, args.seed + 97))
    metrics.update(prediction_diagnostics(probabilities))
    if args.experiment in {'prior', 'longtail', 'size', 'nonuniform_ablation'}:
        train_probs, train_labels = predict(model, bundle.train_eval, device, args.eval_batch_size)
        if args.experiment in {'prior', 'longtail'}:
            kl, marginal, assignment = aligned_prior_kl(target, train_probs.mean(0), args.eps)
            metrics.update(prior_kl=kl, aligned_train_marginal=marginal.tolist(), prior_assignment=assignment.tolist())
        if degree is not None:
            metrics.update(training_metrics(train_labels, train_probs, degree))
    metrics.update(rho=args.rho, alpha=likelihood_rho, lambda_pi=objective.lambda_eff,
                   seed=args.seed, epoch=args.epochs)
    save_final(output, model, args, metrics, optimizer)
