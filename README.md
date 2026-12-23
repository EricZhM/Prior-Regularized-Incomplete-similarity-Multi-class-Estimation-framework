# PRIME

Code for **Multi-Class Learning from Incomplete Same-Class Relations: Recovery and Robustness**.
PRIME combines an incomplete-similarity likelihood with permutation-invariant class-prior matching. PRIME+Ent adds an instance-entropy penalty.

## Environment

Use Python 3.10 or newer and a CUDA-enabled PyTorch installation. Neural-network training requires an NVIDIA GPU. Install a matching PyTorch/torchvision pair for your CUDA environment, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Run all commands from this directory. Each command runs one setting and one seed. Use separate output directories for different settings; the final epoch determines the reported model.

## Data

MNIST, FashionMNIST, KMNIST, CIFAR-10 and STL-10 use the official torchvision splits. `--download` downloads missing files. The default layout is:

```text
datasets/
  MNIST/raw/
  FashionMNIST/raw/
  KMNIST/raw/
  cifar-10-batches-py/
  stl10_binary/
```

STL-10 can also be read from `datasets/stl10_binary.tar.gz`. Set `--data-root` to use another location.

Obtain DanishFungi24 images from the dataset provider. Place the required images under `datasets/DanishFungi24/DF20_300/`, or supply the image archive with `--data-archive`. The two files in `data/fungi_split/` contain only the identifiers, species labels and observation identifiers needed for the fixed train/test split. Natural relations are reconstructed from observation identifiers.

For DeepFashion In-shop, obtain the `Marqo/deepfashion-inshop` Parquet dataset from Hugging Face and place its Parquet files under `datasets/DeepFashion/`. The loader uses embedded images, product identifiers and `category2` labels. It reconstructs the stratified product split with seed 1 and samples controlled same-class relations at mean degree 50 with seed 1. Raw datasets and pretrained weights are not included. The real-data models use torchvision's ImageNet-1K V1 ResNet-18 weights, downloaded on first use if absent.

## Basic training

```bash
python train.py --dataset mnist --download --seed 0 --rho 0.2 --output outputs/mnist
python train.py --dataset mnist --method prime_ent --seed 0 --rho 0.2 --output outputs/mnist_ent
python evaluate.py outputs/mnist/final.pt --data-root datasets
```

The controlled-data defaults are 40 epochs, 200 updates per epoch, 512 pairs, 1,024 prior instances, Adam with learning rate 0.001, and final-epoch evaluation. The grayscale datasets use the original 32/64-channel CNN. CIFAR-10 and STL-10 use the modified ResNet-18; STL-10 inputs are resized to 32 x 32.

## Controlled experiments

The following commands use `train.py`. For the five-dataset experiments, choose `mnist`, `fashionmnist`, `kmnist`, `cifar10` or `stl10`; use seeds 0, 1 and 2 and reveal rates 0.2 and 0.5. All runs include instance and relation evaluation.

```bash
python train.py --dataset cifar10 --rho 0.2 --seed 0 --output outputs/cifar10
python train.py --dataset stl10 --method prime_ent --rho 0.5 --seed 1 --output outputs/stl10_ent
```

The true-rate sweep uses FashionMNIST and KMNIST with `--rho` set to 0.1, 0.2, 0.3, 0.5, 0.8 or 1.0. `--alpha` changes only the fitted rate. `--estimate-alpha` uses the retained candidate-pair estimator; `--estimate-pairs` controls its sample count and `--estimation-sampling` selects natural or enriched candidates.

```bash
python train.py --dataset fashionmnist --rho 0.1 --output outputs/true_rate
python train.py --dataset mnist --rho 0.5 --alpha 0.75 --output outputs/fitted_rate
python train.py --dataset mnist --rho 0.2 --estimate-alpha --estimate-pairs 100000 --output outputs/estimated_rate
```

`--lambda-pi` controls prior strength, and `--lambda-ent` controls the PRIME+Ent penalty. `--method prime_no_prior` uses only the incomplete-similarity likelihood. `--prior-scale-mode rho_scaled` uses the reference coefficient `lambda_ref x alpha / 0.2`, where `--lambda-pi` supplies `lambda_ref`. Otherwise the coefficient is fixed. Main runs default to a fixed unit weight; sparse runs default to rate scaling.

Prior perturbation, long-tailed data and class-count experiments share the same loop:

```bash
python train.py --dataset mnist --lambda-pi 0.1 --output outputs/prior_weight
python train.py --dataset mnist --experiment prior --prior perturbed --prior-strength 0.2 --output outputs/prior_perturbation
python train.py --dataset mnist --experiment longtail --prior empirical --output outputs/longtail
python train.py --dataset mnist --experiment longtail --prior uniform --output outputs/longtail_uniform
python train.py --dataset mnist --experiment longtail --prior perturbed --prior-strength 0.2 --output outputs/longtail_perturbed
python train.py --dataset fashionmnist --experiment classes --num-classes 8 --method prime_no_prior --output outputs/classes8
python train.py --dataset fashionmnist --experiment classes --num-classes 12 --prior uniform --output outputs/classes12_prior
```

For prior perturbation, use strengths 0, 0.1, 0.2, 0.4 and 0.8. The long-tail generator uses imbalance factor 10 and head count 5,000; it writes the deterministically generated indices to the selected output directory. Class-count settings are 8, 10 and 12. These experiments default to exact 50/50 same-class/different-class candidate sampling. Labels are used only to construct synthetic supervision and aggregate priors.

```bash
python train.py --dataset fashionmnist --experiment nonuniform --mechanism clean --output outputs/reveal_clean
python train.py --dataset fashionmnist --experiment nonuniform --mechanism class_dependent --output outputs/reveal_class
python train.py --dataset cifar10 --experiment nonuniform --mechanism feature_dependent --feature-delta 1.0 --output outputs/reveal_feature
python train.py --dataset cifar10 --experiment nonuniform --mechanism incorrect_reveals --noise-rate 0.05 --output outputs/reveal_noise
python train.py --dataset cifar10 --experiment nonuniform_ablation --mechanism feature_dependent --output outputs/reveal_prior
python train.py --dataset cifar10 --experiment nonuniform_ablation --mechanism feature_dependent --method prime_no_prior --output outputs/reveal_no_prior
```

The paired nonuniform ablation preserves its shared pair schedule, initialization and prior forward passes. Its two arms differ in the prior coefficient. Class-dependent rates default to 0.05 and 0.35. The nonuniform and ablation profiles retain their respective fixed observation namespaces.

```bash
python train.py --dataset mnist --experiment sparse --d-plus 0.5 --output outputs/sparse_mnist
python train.py --dataset cifar10 --experiment sparse --d-plus 2 --output outputs/sparse_cifar10
python train.py --dataset fashionmnist --experiment size --instances 30000 --relations 5000 --output outputs/size_budget
```

Sparse degree settings are 0.5, 1, 2, 4 and 8. Sample-size settings use 10,000 or 30,000 instances and 5,000 or 15,000 links. Keep `--nested-max-relations 15000` for both budgets to preserve the nested edge sets. Sparse training uses revealed/unrevealed strata with population importance weights and the effective reveal rate.

## MNIST fitted-rate and calibration experiments

The MNIST rate experiments retain their separate fixed-graph generator, label-isolated learner and numerical stabilization. Graphs and evaluation pairs are shared through `--cache`; all fitted rates for the same seed and observation mechanism use the same graph and initialization.

```bash
python -m experiments.mnist.run --rho 0.2 --alpha 0.05 --output outputs/mnist_alpha005
python -m experiments.mnist.run --rho 0.2 --alpha p_z --output outputs/mnist_density
python -m experiments.mnist.run --rho 0.2 --alpha 0.02 --lambda-pi 1 --output outputs/mnist_fixed_prior
python -m experiments.mnist.run --rho 0.2 --alpha 0.02 --lambda-pi "5*alpha" --output outputs/mnist_scaled_prior
python -m experiments.mnist.run --rho 0.5 --alpha p_z --lambda-pi "5*alpha" --prior uniform --output outputs/mnist_uniform_prior
python -m experiments.mnist.run --mechanism class_dependent --alpha 0.05 --output outputs/mnist_class
python -m experiments.mnist.run --mechanism feature_dependent --alpha 0.05 --output outputs/mnist_feature
python -m experiments.mnist.run --balanced --alpha sqrt_rho --output outputs/mnist_boundary
python -m experiments.boundary --output outputs/analytic_boundary
```

The broad fitted-rate grid is `p_z`, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60 and 0.80. The heterogeneous grid is `p_z`, 0.025, 0.05, 0.10, 0.20 and 0.35. The prior-weight comparison uses 0.02, 0.05, 0.10, 0.15 and 0.20 with weights 0, 1 and `5*alpha`. Matched-rate comparisons use true rates 0.2 and 0.5, with weights 0 and 1.

Balanced settings are 0.35, 0.40, 0.425, 0.44, `sqrt_rho`, 0.46, 0.475, 0.50, 0.55 and 0.60. The fixed split is reconstructed with the original train/test selection seeds. Evaluation includes all ordered test pairs, including self-pairs, for the balanced risk calculation. Other MNIST rate runs use the shared 200,000 sampled test pairs and evaluate initialization and every epoch. Risk differences remain signed; both applicable calibration bounds and their Monte Carlo errors are retained.

## Real-data experiments

```bash
python -m experiments.real.run --dataset fungi --data-root datasets/DanishFungi24 --prepare-only
python -m experiments.real.run --dataset fungi --data-root datasets/DanishFungi24 --seed 1 --output outputs/fungi
python -m experiments.real.run --dataset deepfashion --data-root datasets/DeepFashion --prepare-only
python -m experiments.real.run --dataset deepfashion --data-root datasets/DeepFashion --seed 1 --output outputs/deepfashion
```

Use `--method prime_no_prior` for the prior ablation. The complete pretrained backbone is fine-tuned with Adam at learning rates 0.0001 for the backbone and 0.001 for the classifier. The original probability-space gradient calculation retains effective 256/256 relation strata and a 1,024-instance prior batch while processing image microbatches of 64. Use `--image-micro-batch-size` to specify another microbatch size; this also changes training BatchNorm grouping. AMP is enabled by default.

## Evaluation and outputs

Runs write `epochs.csv`, `metrics.json` and `final.pt` under `--output`. Data preparation may additionally write split indices, relation graphs and image caches. The repository contains none of these generated outputs. Intermediate evaluation never selects checkpoints.

ACC-H uses a one-to-one Hungarian assignment; class-count experiments use rectangular assignment. NMI, Pair AUC/AP, similarity gap and active-class counts are included in controlled-data evaluation. Macro-F1 and balanced accuracy are included in the MNIST rate and real-data evaluators. Real-data ACC-H, Macro-F1 and balanced accuracy are percentages; their other metrics, and the controlled-data metrics, use the 0-1 scale. The balanced MNIST entry also writes ideal and clipped all-pair risks to `all_pairs_risk.json`.

```bash
python evaluate.py outputs/mnist_alpha005/final.pt --data-root datasets
python evaluate.py outputs/fungi/final.pt --data-root datasets/DanishFungi24
python evaluate.py outputs/deepfashion/final.pt --data-root datasets/DeepFashion
```
