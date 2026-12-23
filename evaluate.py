"""Evaluate a final checkpoint produced by this repository."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_dataset_bundle
from data.controlled import rectangular_clustering_metrics
from models import build_model
from utils.metrics import clustering_metrics, pair_metrics, prediction_diagnostics
from utils.runtime import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('datasets'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--cache', type=Path, default=Path('outputs/evaluation_cache'))
    parser.add_argument('--data-archive', type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved = checkpoint['settings']
    if 'experiment' in saved:
        bundle = load_dataset_bundle(saved['dataset'], args.data_root, saved['seed'],
                                     max_test=saved.get('max_test'))
        model = build_model(saved['dataset'], saved['num_classes']).to(device)
        model.load_state_dict(checkpoint['model'])
        probs, labels = predict(model, bundle.test, device, args.batch_size)
        metrics = (rectangular_clustering_metrics(labels, probs) if saved['experiment'] == 'classes'
                   else clustering_metrics(labels, probs))
        metrics.update(pair_metrics(labels, probs, saved['eval_pair_max'], saved['seed'] + 97))
        metrics.update(prediction_diagnostics(probs))
    elif saved.get('dataset') in {'fungi', 'deepfashion'}:
        from experiments.real.run import prepare, fungi_model, fashion_model
        from experiments.real.finetune import predict_images
        from experiments.real.evaluation import evaluate_test, _test_metrics
        settings = argparse.Namespace(**{**saved, 'data_root': args.data_root,
            'data_archive': args.data_archive, 'cache': args.cache})
        _, test, _, pixels, _, pi, _ = prepare(settings)
        model = (fungi_model(saved['seed'], pretrained=False) if saved['dataset'] == 'fungi'
                 else fashion_model(len(pi), saved['seed'], pretrained=False)).to(device)
        model.load_state_dict(checkpoint['model'])
        probs = predict_images(model, pixels, device, args.batch_size, saved['amp'] and device.type == 'cuda')
        metrics = evaluate_test(test.labels_evaluation_only, probs)[0] if saved['dataset'] == 'fungi' else _test_metrics(test.labels_evaluation_only, probs)
    else:
        from experiments.mnist.generation import load_mnist, fixed_eval_pairs
        from experiments.mnist.learner import images_to_tensor
        from experiments.mnist.balanced import balanced_indices, all_test_risk
        from experiments.mnist.evaluation import Evaluator
        from experiments.mnist.run import explicit_nonfinite
        _, _, raw, labels = load_mnist(args.data_root)
        if saved['balanced']:
            indices = balanced_indices(labels, 20261222)
            raw, labels = raw[indices], labels[indices]
        model = build_model('mnist', 10).to(device)
        model.load_state_dict(checkpoint['model'])
        model.eval()
        images = images_to_tensor(raw)
        with torch.inference_mode():
            probs = np.concatenate([torch.softmax(model(images[i:i+args.batch_size].to(device)), 1).cpu().numpy()
                                    for i in range(0, len(images), args.batch_size)])
        i, j, _ = fixed_eval_pairs(args.cache, len(labels), saved['eval_pairs'], saved['eval_seed'])
        alpha = checkpoint['metrics']['alpha']
        lower = saved['rho'] if saved['mechanism'] == 'uniform' else .05
        evaluator = Evaluator(raw, labels, (i, j), saved['mechanism'], saved['rho'], lower, saved['eps'])
        metrics = evaluator.evaluate(probs, alpha)
        if saved['balanced']:
            metrics['all_pairs_ideal'] = explicit_nonfinite(all_test_risk(probs, labels, alpha, eps=None))
            metrics['all_pairs_pclip'] = explicit_nonfinite(all_test_risk(probs, labels, alpha, eps=1e-8))
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == '__main__':
    main()
