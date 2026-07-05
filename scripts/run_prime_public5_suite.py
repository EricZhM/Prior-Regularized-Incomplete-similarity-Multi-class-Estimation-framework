"""Run the PRIME / PU-MCL public-five experiment suite.

This script is a thin orchestrator. It calls run_paper_pu_mcl_vision.py for
training runs and collect_pu_mcl_results.py for final aggregation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PRIME public-five PU-MCL suite.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/prime_public5"))
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--backbone", choices=["auto", "simple_cnn", "resnet18"], default="auto")
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def command_to_text(command: List[str]) -> str:
    return " ".join(command)


def common_runner_args(
    args: argparse.Namespace,
    output_dir: Path,
    lambda_prior: str = "1.0",
    lambda_ent: str = "0.05",
) -> List[str]:
    command = [
        args.python,
        str(repo_root() / "scripts" / "run_paper_pu_mcl_vision.py"),
        "--data-root",
        str(args.data_root),
        "--output-root",
        str(output_dir),
        "--epochs",
        "40",
        "--steps-per-epoch",
        "200",
        "--pair-batch-size",
        "512",
        "--same-pair-prob",
        "0.5",
        "--eval-every",
        "5",
        "--eval-train-max",
        "5000",
        "--eval-pair-max",
        "50000",
        "--backbone",
        args.backbone,
        "--optimizer",
        "adamw",
        "--lr",
        "0.001",
        "--scheduler",
        "none",
        "--lambda-prior",
        lambda_prior,
        "--lambda-ent",
        lambda_ent,
        "--prior-batch-size",
        "1024",
        "--prior-mode",
        "empirical",
    ]
    if args.download:
        command.append("--download")
    if args.overwrite:
        command.append("--overwrite")
    return command


def run_command(command: List[str], dry_run: bool) -> None:
    print(command_to_text(command), flush=True)
    if dry_run:
        return
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def run_stage(name: str, details: str, command: List[str], output_dir: Path, dry_run: bool) -> None:
    print(f"[SUITE] Starting {name}: {details}", flush=True)
    start = time.time()
    run_command(command, dry_run)
    print(
        f"[SUITE DONE] {name} | elapsed={format_duration(time.time() - start)} | output={output_dir}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    suite_start = time.time()
    output_root = args.output_root

    main_output = output_root / "main"
    rho_output = output_root / "rho_scan"
    prior_root = output_root / "lambda_prior"
    entropy_root = output_root / "lambda_entropy"
    collection_output = output_root / "collection"

    main_cmd = common_runner_args(args, main_output) + [
        "--datasets",
        "mnist",
        "fashionmnist",
        "kmnist",
        "cifar10",
        "stl10",
        "--rhos",
        "0.2",
        "0.5",
        "--seeds",
        "0",
        "1",
        "2",
        "--variants",
        "hard_mcl",
        "pu_mcl",
        "pu_mcl_prior",
        "pu_mcl_prior_entropy",
    ]
    run_stage(
        "main experiments",
        "datasets=mnist,fashionmnist,kmnist,cifar10,stl10 | rhos=0.2,0.5 | seeds=0,1,2",
        main_cmd,
        main_output,
        args.dry_run,
    )

    rho_cmd = common_runner_args(args, rho_output) + [
        "--datasets",
        "mnist",
        "kmnist",
        "--rhos",
        "0.1",
        "0.2",
        "0.3",
        "0.5",
        "0.8",
        "1.0",
        "--seeds",
        "0",
        "1",
        "2",
        "--variants",
        "hard_mcl",
        "pu_mcl_prior",
        "pu_mcl_prior_entropy",
    ]
    run_stage(
        "rho robustness",
        "datasets=mnist,kmnist | rhos=0.1,0.2,0.3,0.5,0.8,1.0 | seeds=0,1,2",
        rho_cmd,
        rho_output,
        args.dry_run,
    )

    for value in ["0.0", "0.1", "0.5", "1.0", "2.0"]:
        output_dir = prior_root / f"lambda_{value}"
        prior_cmd = common_runner_args(args, output_dir, lambda_prior=value) + [
            "--datasets",
            "mnist",
            "kmnist",
            "--rhos",
            "0.2",
            "--seeds",
            "0",
            "1",
            "2",
            "--variants",
            "pu_mcl_prior",
        ]
        run_stage(
            "prior ablation",
            f"datasets=mnist,kmnist | rho=0.2 | lambda-prior={value} | seeds=0,1,2",
            prior_cmd,
            output_dir,
            args.dry_run,
        )

    for value in ["0.0", "0.01", "0.05", "0.1"]:
        output_dir = entropy_root / f"lambda_{value}"
        entropy_cmd = common_runner_args(args, output_dir, lambda_ent=value) + [
            "--datasets",
            "mnist",
            "kmnist",
            "--rhos",
            "0.2",
            "--seeds",
            "0",
            "1",
            "2",
            "--variants",
            "pu_mcl_prior_entropy",
        ]
        run_stage(
            "entropy ablation",
            f"datasets=mnist,kmnist | rho=0.2 | lambda-ent={value} | seeds=0,1,2",
            entropy_cmd,
            output_dir,
            args.dry_run,
        )

    collect_cmd = [
        args.python,
        str(repo_root() / "scripts" / "collect_pu_mcl_results.py"),
        "--roots",
        str(output_root),
        "--output-dir",
        str(collection_output),
        "--expected-epochs",
        "40",
        "--verbose",
    ]
    run_stage(
        "result collection",
        f"roots={output_root}",
        collect_cmd,
        collection_output,
        args.dry_run,
    )

    print(
        f"[ALL DONE] output_root={output_root} | elapsed={format_duration(time.time() - suite_start)} | "
        f"collection_report={collection_output / 'result_report.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
