"""Run the paper PU-MCL vision experiments and aggregate results.

This orchestration script calls scripts/pu_mcl_cifar.py once per
dataset/rho/seed condition. It does not implement training logic, does not use
supervised cross entropy, and does not save model checkpoints.

Recommended paper run:
    python scripts/run_paper_pu_mcl_vision.py --data-root data --output-root outputs/paper_pu_mcl_vision --datasets cifar10 svhn --rhos 0.2 0.5 --seeds 0 1 2 --epochs 40 --steps-per-epoch 200 --pair-batch-size 512 --same-pair-prob 0.5 --eval-every 5 --eval-train-max 5000 --optimizer adamw --lr 0.001 --scheduler none --lambda-prior 1.0 --lambda-ent 0.05 --prior-batch-size 1024 --prior-mode empirical --download

Dry run:
    python scripts/run_paper_pu_mcl_vision.py --dry-run

Resume after interruption:
    python scripts/run_paper_pu_mcl_vision.py

Force rerun:
    python scripts/run_paper_pu_mcl_vision.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pandas is required to aggregate experiment results.") from exc


@dataclass
class RunSpec:
    dataset: str
    rho: float
    seed: int
    variants: List[str]
    backbone: str
    output_dir: Path
    command: List[str]
    svhn_augment: str = "na"
    status: str = "pending"
    return_code: Optional[int] = None
    error_message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and aggregate paper PU-MCL vision experiments."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/paper_pu_mcl_vision"))
    parser.add_argument("--datasets", nargs="+", default=["cifar10", "svhn"], choices=["mnist", "fashionmnist", "kmnist", "cifar10", "svhn", "cifar100", "stl10"])
    parser.add_argument("--backbone", choices=["auto", "simple_cnn", "resnet18"], default="auto")
    parser.add_argument("--rhos", nargs="+", type=float, default=[0.2, 0.5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--pair-batch-size", type=int, default=512)
    parser.add_argument("--same-pair-prob", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-train-max", type=int, default=5000)
    parser.add_argument("--eval-pair-max", type=int, default=50000)
    parser.add_argument("--optimizer", default="adamw", choices=["sgd", "adamw"])
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--scheduler", default="none", choices=["cosine", "none"])
    parser.add_argument("--lambda-prior", type=float, default=1.0)
    parser.add_argument("--lambda-ent", type=float, default=0.05)
    parser.add_argument("--prior-batch-size", type=int, default=1024)
    parser.add_argument("--prior-mode", choices=["empirical", "uniform"], default="empirical")
    parser.add_argument(
        "--svhn-augment",
        choices=["none", "weak", "crop"],
        default="crop",
        help="SVHN-only augmentation mode passed through to pu_mcl_cifar.py.",
    )
    parser.add_argument("--include-plain-pu", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=["hard_mcl", "pu_mcl", "pu_mcl_prior", "pu_mcl_prior_entropy"], default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python", type=str, default=sys.executable)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0 or args.steps_per_epoch <= 0:
        raise ValueError("--epochs and --steps-per-epoch must be positive.")
    if args.pair_batch_size <= 0 or args.prior_batch_size <= 0:
        raise ValueError("--pair-batch-size and --prior-batch-size must be positive.")
    if args.eval_every <= 0 or args.eval_train_max <= 0:
        raise ValueError("--eval-every and --eval-train-max must be positive.")
    if args.eval_pair_max <= 0:
        raise ValueError("--eval-pair-max must be positive.")
    if not (0.0 < args.same_pair_prob <= 1.0):
        raise ValueError("--same-pair-prob must be in (0, 1].")
    if any(rho <= 0.0 or rho > 1.0 for rho in args.rhos):
        raise ValueError("All --rhos values must be in (0, 1].")
    if args.lambda_prior < 0.0 or args.lambda_ent < 0.0:
        raise ValueError("--lambda-prior and --lambda-ent must be non-negative.")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def child_script_path() -> Path:
    path = repo_root() / "scripts" / "pu_mcl_cifar.py"
    if not path.exists():
        raise FileNotFoundError(f"Could not find training script: {path}")
    return path


def rho_name(rho: float) -> str:
    return str(rho)


def variants_for_args(args: argparse.Namespace) -> List[str]:
    if args.variants:
        return list(args.variants)
    variants = ["pu_mcl_prior", "pu_mcl_prior_entropy"]
    if args.include_plain_pu:
        variants.insert(0, "pu_mcl")
    return variants


def resolve_backbone(dataset: str, backbone: str) -> str:
    if backbone != "auto":
        return backbone
    if dataset in {"mnist", "fashionmnist", "kmnist"}:
        return "simple_cnn"
    return "resnet18"


def command_to_text(command: List[str]) -> str:
    return " ".join(command)


def build_command(args: argparse.Namespace, spec_output_dir: Path, dataset: str, rho: float, seed: int, variants: List[str]) -> List[str]:
    command = [
        args.python,
        str(child_script_path()),
        "--dataset",
        dataset,
        "--data-root",
        str(args.data_root),
        "--backbone",
        args.backbone,
        "--seeds",
        str(seed),
        "--epochs",
        str(args.epochs),
        "--steps-per-epoch",
        str(args.steps_per_epoch),
        "--pair-batch-size",
        str(args.pair_batch_size),
        "--rho",
        str(rho),
        "--pair-sampling",
        "enriched",
        "--same-pair-prob",
        str(args.same_pair_prob),
        "--eval-every",
        str(args.eval_every),
        "--eval-train-max",
        str(args.eval_train_max),
        "--eval-pair-max",
        str(args.eval_pair_max),
        "--variants",
        *variants,
        "--optimizer",
        args.optimizer,
        "--lr",
        str(args.lr),
        "--scheduler",
        args.scheduler,
        "--lambda-prior",
        str(args.lambda_prior),
        "--lambda-ent",
        str(args.lambda_ent),
        "--prior-batch-size",
        str(args.prior_batch_size),
        "--prior-mode",
        args.prior_mode,
        "--svhn-augment",
        args.svhn_augment,
        "--output-dir",
        str(spec_output_dir),
    ]
    if args.download:
        command.append("--download")
    return command


def build_run_specs(args: argparse.Namespace) -> List[RunSpec]:
    variants = variants_for_args(args)
    specs: List[RunSpec] = []
    for dataset in args.datasets:
        for rho in args.rhos:
            for seed in args.seeds:
                output_dir = args.output_root / dataset / f"rho_{rho_name(rho)}" / f"seed_{seed}"
                command = build_command(args, output_dir, dataset, rho, seed, variants)
                specs.append(
                    RunSpec(
                        dataset=dataset,
                        rho=rho,
                        seed=seed,
                        variants=list(variants),
                        backbone=resolve_backbone(dataset, args.backbone),
                        output_dir=output_dir,
                        command=command,
                        svhn_augment=args.svhn_augment if dataset == "svhn" else "na",
                    )
                )
    return specs


def try_import_versions() -> Dict[str, object]:
    info: Dict[str, object] = {
        "torch_version": None,
        "torchvision_version": None,
        "cuda_available": False,
        "cuda_device_name": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover
        info["torch_error"] = str(exc)
    try:
        import torchvision

        info["torchvision_version"] = torchvision.__version__
    except Exception as exc:  # pragma: no cover
        info["torchvision_error"] = str(exc)
    return info


def git_commit_hash() -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def experiment_config(args: argparse.Namespace, variants: List[str]) -> Dict[str, object]:
    config: Dict[str, object] = {
        "datasets": args.datasets,
        "rhos": args.rhos,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "pair_batch_size": args.pair_batch_size,
        "pair_sampling": "enriched",
        "same_pair_prob": args.same_pair_prob,
        "eval_every": args.eval_every,
        "eval_train_max": args.eval_train_max,
        "eval_pair_max": args.eval_pair_max,
        "backbone": args.backbone,
        "resolved_backbones": {dataset: resolve_backbone(dataset, args.backbone) for dataset in args.datasets},
        "optimizer": args.optimizer,
        "lr": args.lr,
        "scheduler": args.scheduler,
        "lambda_prior": args.lambda_prior,
        "lambda_ent": args.lambda_ent,
        "prior_batch_size": args.prior_batch_size,
        "prior_mode": args.prior_mode,
        "svhn_augment": args.svhn_augment,
        "variants": variants,
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_executable": args.python,
        "platform": platform.platform(),
        "git_commit": git_commit_hash(),
        "download": args.download,
        "include_plain_pu": args.include_plain_pu,
    }
    config.update(try_import_versions())
    return config


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def manifest_rows(specs: List[RunSpec]) -> List[Dict[str, object]]:
    rows = []
    for spec in specs:
        rows.append(
            {
                "dataset": spec.dataset,
                "rho": spec.rho,
                "seed": spec.seed,
                "variants": " ".join(spec.variants),
                "backbone": spec.backbone,
                "svhn_augment": spec.svhn_augment,
                "output_dir": str(spec.output_dir),
                "command": command_to_text(spec.command),
                "status": spec.status,
                "return_code": spec.return_code,
                "error_message": spec.error_message,
            }
        )
    return rows


def write_manifest(output_root: Path, specs: List[RunSpec]) -> None:
    rows = manifest_rows(specs)
    output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_root / "manifest.csv", index=False)
    write_json(output_root / "manifest.json", rows)


def write_run_files(args: argparse.Namespace, spec: RunSpec) -> None:
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    (spec.output_dir / "run_command.txt").write_text(
        command_to_text(spec.command) + "\n", encoding="utf-8"
    )
    config = {
        "dataset": spec.dataset,
        "rho": spec.rho,
        "seed": spec.seed,
        "variants": spec.variants,
        "backbone": spec.backbone,
        "requested_backbone": args.backbone,
        "svhn_augment": spec.svhn_augment,
        "output_dir": str(spec.output_dir),
        "command": spec.command,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "pair_batch_size": args.pair_batch_size,
        "pair_sampling": "enriched",
        "same_pair_prob": args.same_pair_prob,
        "eval_every": args.eval_every,
        "eval_train_max": args.eval_train_max,
        "eval_pair_max": args.eval_pair_max,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "scheduler": args.scheduler,
        "lambda_prior": args.lambda_prior,
        "lambda_ent": args.lambda_ent,
        "prior_batch_size": args.prior_batch_size,
        "prior_mode": args.prior_mode,
        "svhn_augment": args.svhn_augment,
        "download": args.download,
    }
    write_json(spec.output_dir / "config.json", config)


def stderr_tail(path: Path, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:]


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def print_run_metrics(output_dir: Path) -> None:
    summary_path = output_dir / "summary.csv"
    if not summary_path.exists():
        print("Final metrics: summary.csv missing", flush=True)
        return
    try:
        summary = pd.read_csv(summary_path)
    except Exception as exc:
        print(f"Final metrics: could not read summary.csv: {exc}", flush=True)
        return

    if summary.empty:
        print("Final metrics: summary.csv is empty", flush=True)
        return

    if "epoch" in summary.columns:
        idx = summary.groupby(["variant"])["epoch"].idxmax()
        summary = summary.loc[idx].sort_values("variant")

    metric_cols = [
        "variant",
        "test_acc_hungarian",
        "test_nmi",
        "test_ari",
        "test_active_clusters",
        "test_max_cluster_frac",
        "collapse_flag",
        "test_pair_auc",
        "test_pair_ap",
        "test_q_gap",
    ]
    if "test_acc_hungarian" not in summary.columns and "test_acc" in summary.columns:
        summary["test_acc_hungarian"] = summary["test_acc"]
    metric_cols = [col for col in metric_cols if col in summary.columns]
    dataset = summary["dataset"].iloc[0] if "dataset" in summary.columns else "unknown"
    rho = summary["rho"].iloc[0] if "rho" in summary.columns else "unknown"
    seed = summary["seed"].iloc[0] if "seed" in summary.columns else "unknown"
    print(f"[SUMMARY] dataset={dataset} rho={rho} seed={seed}", flush=True)
    print(summary[metric_cols].to_string(index=False), flush=True)


def stream_subprocess(command: List[str], stdout_path: Path, stderr_path: Path) -> int:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )

    def pump(stream, log_file, console) -> None:
        try:
            for line in iter(stream.readline, ""):
                log_file.write(line)
                log_file.flush()
                print(line, end="", file=console, flush=True)
        finally:
            stream.close()

    with stdout_path.open("w", encoding="utf-8") as stdout_f, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_f:
        threads = [
            threading.Thread(target=pump, args=(process.stdout, stdout_f, sys.stdout), daemon=True),
            threading.Thread(target=pump, args=(process.stderr, stderr_f, sys.stderr), daemon=True),
        ]
        for thread in threads:
            thread.start()
        return_code = process.wait()
        for thread in threads:
            thread.join()
    return int(return_code)


def run_one(args: argparse.Namespace, spec: RunSpec) -> None:
    summary_path = spec.output_dir / "summary.csv"
    print(f"Output: {spec.output_dir}", flush=True)
    print(f"Command: {command_to_text(spec.command)}", flush=True)

    if summary_path.exists() and not args.overwrite:
        spec.status = "skipped_existing"
        print_run_metrics(spec.output_dir)
        return

    if args.overwrite and spec.output_dir.exists():
        shutil.rmtree(spec.output_dir)

    write_run_files(args, spec)

    if args.dry_run:
        spec.status = "dry_run"
        return

    stdout_path = spec.output_dir / "stdout.log"
    stderr_path = spec.output_dir / "stderr.log"
    return_code = stream_subprocess(spec.command, stdout_path, stderr_path)

    spec.return_code = return_code
    if return_code == 0:
        if summary_path.exists() and (spec.output_dir / "metrics.csv").exists():
            spec.status = "completed"
            print_run_metrics(spec.output_dir)
        else:
            spec.status = "failed"
            spec.error_message = "Training command returned 0 but summary.csv or metrics.csv is missing."
            print(spec.error_message, flush=True)
    else:
        spec.status = "failed"
        spec.error_message = stderr_tail(stderr_path)
        print(
            f"Run failed with return_code={return_code}. See {stderr_path}",
            flush=True,
        )


def normalize_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "test_acc_hungarian" not in df.columns and "test_acc" in df.columns:
        df["test_acc_hungarian"] = df["test_acc"]
    if "collapse_flag" in df.columns:
        df["collapse_flag"] = df["collapse_flag"].astype(float)
    return df


def read_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"WARNING: missing result file: {path}", flush=True)
        return None
    return pd.read_csv(path)


def add_run_metadata(df: pd.DataFrame, spec: RunSpec, args: argparse.Namespace) -> pd.DataFrame:
    df = df.copy()
    df["dataset"] = spec.dataset
    df["rho"] = spec.rho
    df["seed"] = spec.seed
    df["backbone"] = spec.backbone
    df["output_dir"] = str(spec.output_dir)
    if "svhn_augment" not in df.columns:
        df["svhn_augment"] = spec.svhn_augment
    else:
        df["svhn_augment"] = df["svhn_augment"].fillna(spec.svhn_augment)
    df["epochs"] = args.epochs
    df["steps_per_epoch"] = args.steps_per_epoch
    df["pair_batch_size"] = args.pair_batch_size
    df["scheduler"] = args.scheduler
    return normalize_result_columns(df)


def aggregate_results(args: argparse.Namespace, specs: List[RunSpec]) -> Dict[str, pd.DataFrame]:
    summary_frames = []
    metrics_frames = []
    for spec in specs:
        if spec.status == "failed" or spec.status == "dry_run":
            continue
        summary_df = read_csv_if_exists(spec.output_dir / "summary.csv")
        metrics_df = read_csv_if_exists(spec.output_dir / "metrics.csv")
        if summary_df is not None:
            summary_frames.append(add_run_metadata(summary_df, spec, args))
        if metrics_df is not None:
            metrics_frames.append(add_run_metadata(metrics_df, spec, args))

    results: Dict[str, pd.DataFrame] = {}
    if summary_frames:
        all_summary = pd.concat(summary_frames, ignore_index=True)
        all_summary.to_csv(args.output_root / "all_summary.csv", index=False)
        results["all_summary"] = all_summary
    else:
        print("WARNING: no summary.csv files were available for aggregation.", flush=True)

    if metrics_frames:
        all_metrics = pd.concat(metrics_frames, ignore_index=True)
        all_metrics.to_csv(args.output_root / "all_metrics.csv", index=False)
        results["all_metrics"] = all_metrics
    else:
        print("WARNING: no metrics.csv files were available for aggregation.", flush=True)

    return results


def final_epoch_table(all_summary: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    df = all_summary.copy()
    group_cols = ["dataset", "rho", "seed", "backbone", "variant"] if "backbone" in df.columns else ["dataset", "rho", "seed", "variant"]
    idx = df.groupby(group_cols)["epoch"].idxmax()
    final_df = df.loc[idx].sort_values(group_cols).reset_index(drop=True)
    cols = [
        "dataset",
        "rho",
        "seed",
        "backbone",
        "svhn_augment",
        "variant",
        "epoch",
        "loss_total",
        "loss_pair",
        "loss_prior",
        "loss_entropy",
        "obs_z_pos_rate",
        "expected_z_pos_rate",
        "train_acc_hungarian",
        "train_nmi",
        "train_ari",
        "test_acc_hungarian",
        "test_nmi",
        "test_ari",
        "test_entropy",
        "test_active_clusters",
        "test_max_cluster_frac",
        "collapse_flag",
        "test_pair_auc",
        "test_pair_ap",
        "test_same_q_mean",
        "test_diff_q_mean",
        "test_q_gap",
    ]
    cols = [col for col in cols if col in final_df.columns]
    final_df[cols].to_csv(output_root / "paper_final_epoch_table.csv", index=False)
    return final_df


def mean_std_table(final_df: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    df = final_df.copy()
    df["collapse_flag"] = df["collapse_flag"].astype(float)
    group_cols = ["dataset", "rho", "backbone", "svhn_augment", "variant"]
    group_cols = [col for col in group_cols if col in df.columns]
    agg_map = {
        "test_acc_hungarian": ["mean", "std"],
        "test_nmi": ["mean", "std"],
        "test_ari": ["mean", "std"],
        "test_entropy": ["mean", "std"],
        "test_active_clusters": ["mean", "std"],
        "test_max_cluster_frac": ["mean", "std"],
        "test_pair_auc": ["mean", "std"],
        "test_pair_ap": ["mean", "std"],
        "test_same_q_mean": ["mean", "std"],
        "test_diff_q_mean": ["mean", "std"],
        "test_q_gap": ["mean", "std"],
        "loss_total": ["mean", "std"],
        "collapse_flag": ["mean"],
    }
    agg_map = {key: value for key, value in agg_map.items() if key in df.columns}
    table = df.groupby(group_cols, as_index=False).agg(agg_map)
    table.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in table.columns
    ]
    table = table.rename(columns={"collapse_flag_mean": "collapse_rate"})
    table.to_csv(output_root / "paper_mean_std_table.csv", index=False)
    return table


def fmt_mean_std(row: pd.Series, base: str) -> str:
    mean = row.get(f"{base}_mean", float("nan"))
    std = row.get(f"{base}_std", float("nan"))
    return f"{mean:.4f} ± {std:.4f}"


def dataset_label(dataset: str) -> str:
    return {
        "mnist": "MNIST",
        "fashionmnist": "FashionMNIST",
        "kmnist": "KMNIST",
        "cifar10": "CIFAR10",
        "svhn": "SVHN",
        "cifar100": "CIFAR100",
        "stl10": "STL10",
    }.get(dataset, dataset)


def markdown_table(mean_std: pd.DataFrame, output_root: Path) -> None:
    lines = [
        "| Dataset | rho | Backbone | Variant | Acc | NMI | ARI | Pair AUC | Pair AP | Q gap | Active clusters | Max cluster frac |",
        "| ------- | --: | -------- | ------- | --: | --: | --: | --: | --: | --: | --------------: | ---------------: |",
    ]
    sort_cols = [col for col in ["dataset", "rho", "backbone", "variant"] if col in mean_std.columns]
    for _, row in mean_std.sort_values(sort_cols).iterrows():
        lines.append(
            "| "
            f"{dataset_label(str(row['dataset']))} | "
            f"{float(row['rho']):.1f} | "
            f"{row.get('backbone', 'na')} | "
            f"{row['variant']} ({row.get('svhn_augment', 'na')}) | "
            f"{fmt_mean_std(row, 'test_acc_hungarian')} | "
            f"{fmt_mean_std(row, 'test_nmi')} | "
            f"{fmt_mean_std(row, 'test_ari')} | "
            f"{fmt_mean_std(row, 'test_pair_auc')} | "
            f"{fmt_mean_std(row, 'test_pair_ap')} | "
            f"{fmt_mean_std(row, 'test_q_gap')} | "
            f"{fmt_mean_std(row, 'test_active_clusters')} | "
            f"{fmt_mean_std(row, 'test_max_cluster_frac')} |"
        )
    (output_root / "paper_mean_std_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_failed_runs(output_root: Path, specs: List[RunSpec]) -> None:
    failed = [row for row in manifest_rows(specs) if row["status"] == "failed"]
    if failed:
        pd.DataFrame(failed).to_csv(output_root / "failed_runs.csv", index=False)
    else:
        empty_cols = [
            "dataset",
            "rho",
            "seed",
            "variants",
            "backbone",
            "svhn_augment",
            "output_dir",
            "command",
            "return_code",
            "error_message",
        ]
        pd.DataFrame(columns=empty_cols).to_csv(output_root / "failed_runs.csv", index=False)


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    variants = variants_for_args(args)
    specs = build_run_specs(args)
    config = experiment_config(args, variants)
    write_json(args.output_root / "experiment_config.json", config)

    print(f"Total runs: {len(specs)}", flush=True)
    print(f"Variants: {variants}", flush=True)
    print(f"Backbone: {args.backbone}", flush=True)
    print(f"Output root: {args.output_root}", flush=True)

    run_start = time.time()
    completed_train_durations: List[float] = []
    skipped_runs = 0
    for idx, spec in enumerate(specs, start=1):
        elapsed = time.time() - run_start
        if completed_train_durations:
            avg = sum(completed_train_durations) / len(completed_train_durations)
            eta = avg * (len(specs) - idx + 1)
            eta_text = format_duration(eta)
            avg_text = format_duration(avg)
        else:
            eta_text = "unknown"
            avg_text = "unknown"
        percent = 100.0 * idx / max(len(specs), 1)
        print(
            f"\n[RUN {idx:02d}/{len(specs):02d} | {percent:.1f}%] "
            f"dataset={spec.dataset} rho={spec.rho} seed={spec.seed} "
            f"variants={','.join(spec.variants)} backbone={spec.backbone}\n"
            f"output={spec.output_dir}\n"
            f"elapsed_total={format_duration(elapsed)} | avg_per_run={avg_text} | eta_total={eta_text}",
            flush=True,
        )

        if (spec.output_dir / "summary.csv").exists() and not args.overwrite:
            print(f"[SKIP {idx:02d}/{len(specs):02d}] existing summary.csv found. Use --overwrite to rerun.", flush=True)

        one_start = time.time()
        run_one(args, spec)
        run_elapsed = time.time() - one_start
        if spec.status == "completed":
            completed_train_durations.append(run_elapsed)
        if spec.status == "skipped_existing":
            skipped_runs += 1
        remaining = len(specs) - idx
        if completed_train_durations:
            eta_after = (sum(completed_train_durations) / len(completed_train_durations)) * remaining
            eta_after_text = format_duration(eta_after)
        else:
            eta_after_text = "unknown"
        status_text = "success" if spec.status in {"completed", "skipped_existing", "dry_run"} else spec.status
        print(
            f"[RUN DONE {idx:02d}/{len(specs):02d}] status={status_text} | "
            f"returncode={spec.return_code} | elapsed={format_duration(run_elapsed)} | "
            f"eta_total={eta_after_text}",
            flush=True,
        )
        write_manifest(args.output_root, specs)

    write_manifest(args.output_root, specs)
    write_failed_runs(args.output_root, specs)

    if args.dry_run:
        print("\nDry run complete. Commands and manifest were written; no training was launched.", flush=True)
        print(f"Manifest: {args.output_root / 'manifest.csv'}", flush=True)
        return

    results = aggregate_results(args, specs)
    if "all_summary" in results:
        final_df = final_epoch_table(results["all_summary"], args.output_root)
        mean_std = mean_std_table(final_df, args.output_root)
        markdown_table(mean_std, args.output_root)
        print(f"\nSaved all_summary: {args.output_root / 'all_summary.csv'}", flush=True)
        print(f"Saved paper_mean_std_table: {args.output_root / 'paper_mean_std_table.csv'}", flush=True)
        print(f"Saved paper markdown table: {args.output_root / 'paper_mean_std_table.md'}", flush=True)
    if "all_metrics" in results:
        print(f"Saved all_metrics: {args.output_root / 'all_metrics.csv'}", flush=True)
    print(f"Manifest: {args.output_root / 'manifest.csv'}", flush=True)
    print(f"Failed runs: {args.output_root / 'failed_runs.csv'}", flush=True)


if __name__ == "__main__":
    main()
