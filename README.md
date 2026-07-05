# PU-MCL / PRIME Public Code

This repository contains the clean runnable code for PU-MCL / PRIME experiments with positive-unlabeled pairwise similarity labels.

The code trains a latent K-class clustering model from pair observations:

```text
P(z_ij = 1 | x_i, x_j) = rho * f(x_i)^T f(x_j)
```

Labels are used only to generate/evaluate pair supervision and, for `--prior-mode empirical`, to estimate the class prior. There is no supervised cross-entropy training.

## Files

```text
scripts/pu_mcl_cifar.py
    Main single-run training script. Supports MNIST, FashionMNIST, KMNIST,
    CIFAR10, CIFAR100, SVHN, and STL10.

scripts/run_paper_pu_mcl_vision.py
    Batch runner over dataset/rho/seed conditions. Calls pu_mcl_cifar.py and
    writes run logs, configs, manifests, and paper-style tables.

scripts/run_prime_public5_suite.py
    Predefined suite for main runs, rho scans, prior ablations, entropy
    ablations, and final result collection.

scripts/collect_pu_mcl_results.py
    Result collector. Scans output folders and writes merged CSV tables plus
    a Markdown report.
```

No historical toy scripts, local output files, cache files, or private experiment summaries are included.

## Install

Use a Python environment with PyTorch and torchvision installed. Then:

```bash
pip install -r requirements.txt
```

For CUDA, install the PyTorch build that matches your system from the official PyTorch instructions.

## Quick Smoke Test

```bash
python scripts/pu_mcl_cifar.py \
  --dataset mnist \
  --data-root data \
  --download \
  --backbone auto \
  --seeds 0 \
  --epochs 2 \
  --steps-per-epoch 20 \
  --pair-batch-size 128 \
  --max-train 5000 \
  --max-test 1000 \
  --rho 0.2 \
  --pair-sampling enriched \
  --same-pair-prob 0.5 \
  --variants hard_mcl pu_mcl pu_mcl_prior pu_mcl_prior_entropy \
  --optimizer adamw \
  --lr 0.001 \
  --scheduler none \
  --lambda-prior 1.0 \
  --lambda-ent 0.05 \
  --prior-batch-size 512 \
  --prior-mode empirical \
  --output-dir outputs/smoke_mnist
```

Important outputs:

```text
outputs/smoke_mnist/metrics.csv
outputs/smoke_mnist/summary.csv
outputs/smoke_mnist/label_distribution.json
```

## Batch Run

```bash
python scripts/run_paper_pu_mcl_vision.py \
  --data-root data \
  --output-root outputs/example_run \
  --datasets mnist fashionmnist kmnist \
  --rhos 0.2 0.5 \
  --seeds 0 1 2 \
  --epochs 40 \
  --steps-per-epoch 200 \
  --pair-batch-size 512 \
  --same-pair-prob 0.5 \
  --eval-every 5 \
  --eval-train-max 5000 \
  --eval-pair-max 50000 \
  --variants hard_mcl pu_mcl pu_mcl_prior pu_mcl_prior_entropy \
  --backbone auto \
  --optimizer adamw \
  --lr 0.001 \
  --scheduler none \
  --lambda-prior 1.0 \
  --lambda-ent 0.05 \
  --prior-batch-size 1024 \
  --prior-mode empirical \
  --download
```

Batch outputs include:

```text
outputs/example_run/manifest.csv
outputs/example_run/all_summary.csv
outputs/example_run/all_metrics.csv
outputs/example_run/paper_final_epoch_table.csv
outputs/example_run/paper_mean_std_table.csv
outputs/example_run/paper_mean_std_table.md
outputs/example_run/failed_runs.csv
```

## Collect Existing Results

```bash
python scripts/collect_pu_mcl_results.py \
  --roots outputs/example_run \
  --output-dir outputs/example_collection \
  --expected-epochs 40 \
  --verbose
```

Read this first:

```text
outputs/example_collection/result_report.md
```

## Main Arguments

```text
--dataset:
    mnist, fashionmnist, kmnist, cifar10, cifar100, svhn, stl10

--variants:
    hard_mcl
    pu_mcl
    pu_mcl_prior
    pu_mcl_prior_entropy

--rho:
    positive observation probability for same-class pairs

--pair-sampling:
    natural or enriched

--same-pair-prob:
    same-class pair rate used by enriched sampling

--prior-mode:
    empirical or uniform

--lambda-prior:
    weight for KL(pi || mean_x f(x))

--lambda-ent:
    weight for per-sample entropy minimization
```

## Method Summary

```text
hard_mcl:
    - z log(p_ij) - (1-z) log(1-p_ij)

pu_mcl:
    - z log(rho p_ij) - (1-z) log(1-rho p_ij)

pu_mcl_prior:
    pu_mcl + lambda_prior * KL(pi || mean_x f(x))

pu_mcl_prior_entropy:
    pu_mcl_prior + lambda_ent * mean_x H(f(x))
```

The main metrics are Hungarian ACC, NMI, ARI, active cluster count, max cluster fraction, pair AUC/AP, and q-gap.
