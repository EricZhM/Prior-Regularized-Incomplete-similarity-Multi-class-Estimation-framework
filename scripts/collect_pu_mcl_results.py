"""
Collect and summarize scattered PU-MCL experiment outputs.

### 汇总所有 outputs
python scripts/collect_pu_mcl_results.py --roots outputs --output-dir outputs/result_collection

### 检查正文实验是否完整
python scripts/collect_pu_mcl_results.py --roots outputs/paper_pu_mcl_vision outputs/pu_mcl_cifar --output-dir outputs/result_collection --expected-epochs 40

### 只看 CIFAR/SVHN 结果
python scripts/collect_pu_mcl_results.py --roots outputs/pu_mcl_cifar outputs/paper_pu_mcl_vision --output-dir outputs/result_collection --expected-epochs 40
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ARTIFACT_NAMES = {
    "metrics.csv",
    "summary.csv",
    "config.json",
    "experiment_config.json",
    "run_command.txt",
    "stdout.log",
    "stderr.log",
}

CORE_FIELDS = [
    "source_dir",
    "experiment_family",
    "dataset",
    "rho",
    "seed",
    "variant",
    "backbone",
    "epoch",
    "epochs",
    "steps_per_epoch",
    "pair_batch_size",
    "pair_sampling",
    "same_pair_prob",
    "optimizer",
    "lr",
    "scheduler",
    "lambda_prior",
    "lambda_ent",
    "prior_batch_size",
    "prior_mode",
    "svhn_augment",
    "cifar100_label_level",
    "loss_total",
    "loss_pair",
    "loss_prior",
    "loss_entropy",
    "obs_z_pos_rate",
    "expected_z_pos_rate",
    "test_acc_hungarian",
    "test_nmi",
    "test_ari",
    "test_entropy",
    "test_max_cluster_frac",
    "test_active_clusters",
    "collapse_flag",
    "test_pair_auc",
    "test_pair_ap",
    "test_same_q_mean",
    "test_diff_q_mean",
    "test_q_gap",
]

CONDITION_FIELDS = [
    "experiment_family",
    "dataset",
    "rho",
    "backbone",
    "variant",
    "pair_sampling",
    "same_pair_prob",
    "prior_mode",
    "svhn_augment",
    "cifar100_label_level",
]

NUMERIC_METRICS = [
    "test_acc_hungarian",
    "test_nmi",
    "test_ari",
    "test_entropy",
    "test_max_cluster_frac",
    "test_active_clusters",
    "test_pair_auc",
    "test_pair_ap",
    "test_same_q_mean",
    "test_diff_q_mean",
    "test_q_gap",
    "loss_total",
]

ALIASES = {
    "test_acc_hungarian": [
        "test_acc_hungarian",
        "test_acc",
        "acc_hungarian",
        "accuracy_hungarian",
        "hungarian_acc",
    ],
    "test_nmi": ["test_nmi", "nmi"],
    "test_ari": ["test_ari", "ari"],
    "test_entropy": ["test_entropy", "entropy"],
    "test_max_cluster_frac": ["test_max_cluster_frac", "max_cluster_frac"],
    "test_active_clusters": ["test_active_clusters", "active_clusters"],
    "collapse_flag": ["collapse_flag", "collapsed", "is_collapsed"],
    "backbone": ["backbone", "model_backbone"],
    "test_pair_auc": ["test_pair_auc", "pair_auc"],
    "test_pair_ap": ["test_pair_ap", "pair_ap"],
    "test_same_q_mean": ["test_same_q_mean", "same_q_mean"],
    "test_diff_q_mean": ["test_diff_q_mean", "diff_q_mean"],
    "test_q_gap": ["test_q_gap", "q_gap"],
    "svhn_augment": ["svhn_augment", "augmentation", "augment"],
    "cifar100_label_level": ["cifar100_label_level", "label_level"],
    "same_pair_prob": ["same_pair_prob", "same_prob"],
    "pair_batch_size": ["pair_batch_size", "batch_size_pairs"],
    "steps_per_epoch": ["steps_per_epoch", "steps"],
}

ERROR_PATTERNS = [
    "Traceback",
    "RuntimeError",
    "KeyboardInterrupt",
    "CUDA out of memory",
]


def warn(message: str) -> None:
    print(f"[warning] {message}", file=sys.stderr)


def normalize_key(key: str) -> str:
    return key.strip().replace("-", "_")


def scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return pd.NA


def parse_value(text: str) -> Any:
    low = text.lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"none", "null", "na"}:
        return pd.NA
    try:
        if re.fullmatch(r"[-+]?\d+", text):
            return int(text)
        if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text):
            return float(text)
    except ValueError:
        pass
    return text


def discover_run_dirs(roots: list[Path]) -> dict[Path, dict[str, Path]]:
    run_dirs: dict[Path, dict[str, Path]] = {}
    for root in roots:
        if not root.exists():
            warn(f"Root does not exist: {root}")
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.name in ARTIFACT_NAMES:
                run_dirs.setdefault(path.parent.resolve(), {})[path.name] = path
    return dict(sorted(run_dirs.items(), key=lambda item: str(item[0]).lower()))


def infer_experiment_family(path: Path) -> Any:
    parts = path.parts
    lower_parts = [part.lower() for part in parts]
    if "outputs" in lower_parts:
        idx = lower_parts.index("outputs")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    for part in reversed(parts):
        if part.startswith("pu_") or "pu_mcl" in part:
            return part
    return pd.NA


def infer_from_path(path: Path) -> dict[str, Any]:
    text = str(path).replace("\\", "/").lower()
    parts = [part.lower() for part in path.parts]
    meta: dict[str, Any] = {"experiment_family": infer_experiment_family(path)}

    known_datasets = ["cifar100", "cifar10", "svhn", "mnist", "stl10", "toy"]
    for dataset in known_datasets:
        if re.search(rf"(^|[^a-z0-9]){re.escape(dataset)}([^a-z0-9]|$)", text):
            meta["dataset"] = dataset
            break

    rho_match = re.search(r"(?:rho[_-]?|rho)(0?\.\d+|\d+(?:\.\d+)?)", text)
    if not rho_match:
        rho_match = re.search(r"rho(\d{2})\b", text)
    if rho_match:
        raw = rho_match.group(1)
        meta["rho"] = int(raw) / 10.0 if raw.isdigit() and len(raw) == 2 and raw.startswith("0") else parse_value(raw)

    seed_match = re.search(r"(?:^|[/_-])seed[_-]?(\d+)(?:$|[/_-])", text)
    if seed_match:
        meta["seed"] = int(seed_match.group(1))

    for part in parts:
        if part in {"pu_mcl", "pu_mcl_prior", "pu_mcl_prior_entropy", "base", "prior", "entropy"}:
            meta["variant"] = part
        if part in {"uniform", "enriched", "balanced"}:
            meta["pair_sampling"] = part
        if part in {"empirical", "oracle", "fixed"}:
            meta["prior_mode"] = part
        if part in {"coarse", "fine"}:
            meta["label_level"] = part
            meta["cifar100_label_level"] = part

    same_pair_match = re.search(r"(?:same_pair_prob|sameprob|same)[_-]?(0?\.\d+|\d+(?:\.\d+)?)", text)
    if same_pair_match:
        meta["same_pair_prob"] = parse_value(same_pair_match.group(1))

    aug_match = re.search(r"(?:aug|augment|augmentation)[_-]?([a-z0-9]+)", text)
    if aug_match:
        meta["augmentation"] = aug_match.group(1)
        meta["svhn_augment"] = aug_match.group(1)

    return meta


def read_json_metadata(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except UnicodeDecodeError:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except Exception as exc:
        warn(f"Could not read JSON {path}: {exc}")
        return {}

    if not isinstance(data, dict):
        return {}
    return {normalize_key(str(key)): scalar(value) for key, value in data.items()}


def parse_run_command(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception as exc:
        warn(f"Could not read command file {path}: {exc}")
        return {}

    try:
        tokens = shlex.split(text, posix=False)
    except ValueError:
        tokens = text.split()

    meta: dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            key = normalize_key(token[2:])
            values: list[str] = []
            j = i + 1
            while j < len(tokens) and not tokens[j].startswith("--"):
                values.append(tokens[j])
                j += 1
            if not values:
                meta[key] = True
            elif len(values) == 1:
                meta[key] = parse_value(values[0])
            elif key in {"variants", "seeds"}:
                meta[key] = ",".join(values)
            i = j
        else:
            i += 1
    return meta


def read_run_metadata(run_dir: Path, artifacts: dict[str, Path]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for name in ("config.json", "experiment_config.json"):
        if name in artifacts:
            meta.update(read_json_metadata(artifacts[name]))
    if "run_command.txt" in artifacts:
        meta.update(parse_run_command(artifacts["run_command.txt"]))
    return meta


def coalesce_aliases(df: pd.DataFrame) -> pd.DataFrame:
    for canonical, aliases in ALIASES.items():
        present = [col for col in aliases if col in df.columns]
        if not present:
            continue
        if canonical not in df.columns:
            df[canonical] = pd.NA
        for col in present:
            if col == canonical:
                continue
            df[canonical] = df[canonical].combine_first(df[col])
    return df


def apply_metadata(df: pd.DataFrame, path_meta: dict[str, Any], config_meta: dict[str, Any], source_dir: Path) -> pd.DataFrame:
    df = coalesce_aliases(df.copy())
    df["source_dir"] = str(source_dir)

    fields = set(CORE_FIELDS) | set(CONDITION_FIELDS) | set(path_meta) | set(config_meta)
    for field in fields:
        if field == "source_dir":
            continue
        config_value = config_meta.get(field, pd.NA)
        path_value = path_meta.get(field, pd.NA)
        if field not in df.columns:
            df[field] = config_value if not pd.isna(config_value) else path_value
        else:
            if not pd.isna(config_value):
                df[field] = df[field].combine_first(pd.Series([config_value] * len(df), index=df.index))
            if not pd.isna(path_value):
                df[field] = df[field].combine_first(pd.Series([path_value] * len(df), index=df.index))

    if "augmentation" in df.columns and "svhn_augment" in df.columns:
        df["svhn_augment"] = df["svhn_augment"].combine_first(df["augmentation"])
    if "label_level" in df.columns and "cifar100_label_level" in df.columns:
        df["cifar100_label_level"] = df["cifar100_label_level"].combine_first(df["label_level"])
    return ensure_core_fields(df)


def ensure_core_fields(df: pd.DataFrame) -> pd.DataFrame:
    for field in CORE_FIELDS:
        if field not in df.columns:
            df[field] = pd.NA
    return df


def read_csv_safe(path: Path, path_meta: dict[str, Any], config_meta: dict[str, Any], source_dir: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        warn(f"Could not read CSV {path}: {exc}")
        return pd.DataFrame(columns=CORE_FIELDS)
    return apply_metadata(df, path_meta, config_meta, source_dir)


def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = [
        "rho",
        "seed",
        "epoch",
        "epochs",
        "steps_per_epoch",
        "pair_batch_size",
        "same_pair_prob",
        "lr",
        "lambda_prior",
        "lambda_ent",
        "prior_batch_size",
        *NUMERIC_METRICS,
        "loss_pair",
        "loss_prior",
        "loss_entropy",
        "obs_z_pos_rate",
        "expected_z_pos_rate",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "collapse_flag" in df.columns:
        df["collapse_flag"] = df["collapse_flag"].map(to_bool_or_na)
    return df


def to_bool_or_na(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return pd.NA


def collapse_numeric(series: pd.Series) -> pd.Series:
    return series.map(lambda value: 1.0 if value is True else (0.0 if value is False else pd.NA))


def final_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=CORE_FIELDS)
    work = normalize_types(df)
    group_cols = ["source_dir", "dataset", "rho", "seed", "backbone", "variant"]
    sort_cols = [col for col in group_cols + ["epoch"] if col in work.columns]
    work = work.sort_values(sort_cols, na_position="last")
    if "epoch" not in work.columns:
        return work.drop_duplicates(group_cols, keep="last")
    idx = work.groupby(group_cols, dropna=False)["epoch"].idxmax()
    idx = idx.dropna().astype(int)
    return work.loc[idx].reset_index(drop=True)


def build_final_results(all_metrics: pd.DataFrame, all_summaries: pd.DataFrame) -> pd.DataFrame:
    metric_final = final_rows(all_metrics)
    summary_final = final_rows(all_summaries)
    if summary_final.empty:
        return metric_final
    if metric_final.empty:
        return summary_final

    group_cols = ["source_dir", "dataset", "rho", "seed", "backbone", "variant"]
    metric_keys = set(map(tuple, metric_final[group_cols].astype(str).to_numpy()))
    summary_keys = summary_final[group_cols].astype(str).apply(tuple, axis=1)
    supplement = summary_final.loc[~summary_keys.isin(metric_keys)]
    return pd.concat([metric_final, supplement], ignore_index=True, sort=False)


def aggregate_conditions(final_df: pd.DataFrame) -> pd.DataFrame:
    if final_df.empty:
        columns = CONDITION_FIELDS + [
            f"{metric}_{suffix}" for metric in NUMERIC_METRICS for suffix in ("mean", "std")
        ] + ["collapse_rate"]
        return pd.DataFrame(columns=columns)

    work = normalize_types(final_df)
    work["collapse_numeric"] = collapse_numeric(work["collapse_flag"])
    aggregations = {metric: ["mean", "std"] for metric in NUMERIC_METRICS}
    aggregations["collapse_numeric"] = ["mean"]
    grouped = work.groupby(CONDITION_FIELDS, dropna=False).agg(aggregations)
    grouped.columns = [
        "collapse_rate" if col[0] == "collapse_numeric" else f"{col[0]}_{col[1]}"
        for col in grouped.columns
    ]
    return grouped.reset_index()


def best_by_condition(final_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dataset",
        "rho",
        "backbone",
        "variant",
        "seed",
        "epoch",
        "test_acc_hungarian",
        "test_nmi",
        "test_ari",
        "test_active_clusters",
        "test_max_cluster_frac",
        "source_dir",
    ]
    if final_df.empty or "test_acc_hungarian" not in final_df.columns:
        return pd.DataFrame(columns=columns)
    work = normalize_types(final_df)
    work = work.dropna(subset=["test_acc_hungarian"])
    if work.empty:
        return pd.DataFrame(columns=columns)
    idx = work.groupby(["dataset", "rho", "backbone", "variant"], dropna=False)["test_acc_hungarian"].idxmax()
    return work.loc[idx, [col for col in columns if col in work.columns]].reset_index(drop=True)


def stderr_excerpt(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    for pattern in ERROR_PATTERNS:
        idx = text.find(pattern)
        if idx >= 0:
            return text[max(0, idx - 300) : idx + 700].replace("\r", "").strip()
    return text[-1000:].replace("\r", "").strip()


def add_issue(
    issues: list[dict[str, Any]],
    source_dir: Path,
    issue_type: str,
    message: str,
    meta: dict[str, Any],
    last_epoch: Any = pd.NA,
    expected_epochs: Any = pd.NA,
    excerpt: str = "",
) -> None:
    issues.append(
        {
            "source_dir": str(source_dir),
            "issue_type": issue_type,
            "message": message,
            "dataset": meta.get("dataset", pd.NA),
            "rho": meta.get("rho", pd.NA),
            "seed": meta.get("seed", pd.NA),
            "variant": meta.get("variant", pd.NA),
            "backbone": meta.get("backbone", pd.NA),
            "last_epoch": last_epoch,
            "expected_epochs": expected_epochs,
            "stderr_excerpt": excerpt,
        }
    )


def build_available_runs(run_dirs: dict[Path, dict[str, Path]]) -> pd.DataFrame:
    rows = []
    for run_dir, artifacts in run_dirs.items():
        path_meta = infer_from_path(run_dir)
        config_meta = read_run_metadata(run_dir, artifacts)
        meta = {**path_meta, **config_meta}
        rows.append(
            {
                "source_dir": str(run_dir),
                "experiment_family": meta.get("experiment_family", pd.NA),
                "dataset": meta.get("dataset", pd.NA),
                "rho": meta.get("rho", pd.NA),
                "seed": meta.get("seed", pd.NA),
                "variant": meta.get("variant", pd.NA),
                "backbone": meta.get("backbone", pd.NA),
                "has_summary": "summary.csv" in artifacts,
                "has_metrics": "metrics.csv" in artifacts,
                "has_config": "config.json" in artifacts or "experiment_config.json" in artifacts,
                "has_run_command": "run_command.txt" in artifacts,
                "has_stdout": "stdout.log" in artifacts,
                "has_stderr": "stderr.log" in artifacts,
            }
        )
    return pd.DataFrame(rows)


def build_issues(
    run_dirs: dict[Path, dict[str, Path]],
    all_metrics: pd.DataFrame,
    final_df: pd.DataFrame,
    expected_epochs_arg: int | None,
) -> pd.DataFrame:
    issues: list[dict[str, Any]] = []
    metrics_by_dir = {
        source_dir: group for source_dir, group in normalize_types(all_metrics).groupby("source_dir", dropna=False)
    } if not all_metrics.empty else {}

    for run_dir, artifacts in run_dirs.items():
        path_meta = infer_from_path(run_dir)
        config_meta = read_run_metadata(run_dir, artifacts)
        meta = {**path_meta, **config_meta}
        has_logs = "stdout.log" in artifacts or "stderr.log" in artifacts
        has_summary = "summary.csv" in artifacts
        has_metrics = "metrics.csv" in artifacts

        if has_logs and not has_summary:
            add_issue(issues, run_dir, "missing_summary", "stdout.log/stderr.log exists but summary.csv is missing.", meta)
        if has_summary and not has_metrics:
            add_issue(issues, run_dir, "missing_metrics", "summary.csv exists but metrics.csv is missing.", meta)

        if "stderr.log" in artifacts:
            excerpt = stderr_excerpt(artifacts["stderr.log"])
            if any(pattern in excerpt for pattern in ERROR_PATTERNS):
                add_issue(issues, run_dir, "stderr_error", "stderr.log contains an error pattern.", meta, excerpt=excerpt)

        if has_metrics:
            source_key = str(run_dir)
            group = metrics_by_dir.get(source_key)
            if group is not None and not group.empty:
                expected = expected_epochs_arg
                if expected is None and "epochs" in group.columns and group["epochs"].notna().any():
                    expected = int(group["epochs"].dropna().max())
                if expected is None and not pd.isna(meta.get("epochs", pd.NA)):
                    expected = int(meta["epochs"])
                if expected is not None:
                    for variant, variant_group in group.groupby("variant", dropna=False):
                        last_epoch = pd.to_numeric(variant_group["epoch"], errors="coerce").max()
                        if pd.notna(last_epoch) and last_epoch < expected:
                            issue_meta = {**meta, "variant": variant}
                            add_issue(
                                issues,
                                run_dir,
                                "incomplete_epochs",
                                f"Last epoch {last_epoch:g} is smaller than expected epochs {expected}.",
                                issue_meta,
                                last_epoch=last_epoch,
                                expected_epochs=expected,
                            )

    if not final_df.empty and "collapse_flag" in final_df.columns:
        for _, row in final_df.loc[final_df["collapse_flag"] == True].iterrows():  # noqa: E712
            add_issue(
                issues,
                Path(str(row["source_dir"])),
                "collapse_detected",
                "collapse_flag=True in final epoch result.",
                row.to_dict(),
                last_epoch=row.get("epoch", pd.NA),
                expected_epochs=row.get("epochs", pd.NA),
            )

    return pd.DataFrame(
        issues,
        columns=[
            "source_dir",
            "issue_type",
            "message",
            "dataset",
            "rho",
            "seed",
            "variant",
            "backbone",
            "last_epoch",
            "expected_epochs",
            "stderr_excerpt",
        ],
    )


def fmt_number(value: Any, digits: int = 4) -> str:
    if pd.isna(value):
        return "NA"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def fmt_mean_std(row: pd.Series, metric: str) -> str:
    return f"{fmt_number(row.get(metric + '_mean'))} +/- {fmt_number(row.get(metric + '_std'))}"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def build_report(
    all_summaries: pd.DataFrame,
    all_metrics: pd.DataFrame,
    final_df: pd.DataFrame,
    mean_std: pd.DataFrame,
    best: pd.DataFrame,
    issues: pd.DataFrame,
) -> str:
    summary_count = int(all_summaries["source_dir"].nunique()) if not all_summaries.empty else 0
    metrics_count = int(all_metrics["source_dir"].nunique()) if not all_metrics.empty else 0
    family_count = int(final_df["experiment_family"].dropna().nunique()) if not final_df.empty else 0

    lines = [
        "# PU-MCL Result Collection Report",
        "",
        f"- summary.csv files scanned: {summary_count}",
        f"- metrics.csv files scanned: {metrics_count}",
        f"- experiment families: {family_count}",
        "",
        "## Runs by Dataset",
        "",
    ]

    if final_df.empty:
        lines.append("No final results were collected.")
    else:
        dataset_counts = final_df.groupby("dataset", dropna=False)["source_dir"].nunique().reset_index(name="runs")
        rows = [[row["dataset"], int(row["runs"])] for _, row in dataset_counts.iterrows()]
        lines.append(markdown_table(["Dataset", "Runs"], rows))

    lines.extend(["", "## Mean +/- Std by Dataset/Rho/Variant", ""])
    if mean_std.empty:
        lines.append("No aggregate results available.")
    else:
        display = mean_std.sort_values(["dataset", "rho", "backbone", "variant"], na_position="last")
        rows = []
        for _, row in display.iterrows():
            rows.append(
                [
                    row.get("dataset", "NA"),
                    fmt_number(row.get("rho")),
                    row.get("backbone", "NA"),
                    row.get("variant", "NA"),
                    fmt_mean_std(row, "test_acc_hungarian"),
                    fmt_mean_std(row, "test_nmi"),
                    fmt_mean_std(row, "test_ari"),
                    fmt_mean_std(row, "test_pair_auc"),
                    fmt_mean_std(row, "test_pair_ap"),
                    fmt_mean_std(row, "test_q_gap"),
                    fmt_mean_std(row, "test_active_clusters"),
                    fmt_mean_std(row, "test_max_cluster_frac"),
                    fmt_number(row.get("collapse_rate")),
                ]
            )
        lines.append(
            markdown_table(
                ["Dataset", "rho", "Backbone", "Variant", "Acc", "NMI", "ARI", "Pair AUC", "Pair AP", "Q gap", "Active clusters", "Max cluster frac", "Collapse rate"],
                rows,
            )
        )

    lines.extend(["", "## Best Results", ""])
    if best.empty:
        lines.append("No best-result table available.")
    else:
        rows = []
        for _, row in best.sort_values(["dataset", "rho", "backbone", "variant"], na_position="last").iterrows():
            rows.append(
                [
                    row.get("dataset", "NA"),
                    fmt_number(row.get("rho")),
                    row.get("backbone", "NA"),
                    row.get("variant", "NA"),
                    row.get("seed", "NA"),
                    row.get("epoch", "NA"),
                    fmt_number(row.get("test_acc_hungarian")),
                    fmt_number(row.get("test_nmi")),
                    fmt_number(row.get("test_ari")),
                    fmt_number(row.get("test_pair_auc")),
                    fmt_number(row.get("test_pair_ap")),
                    fmt_number(row.get("test_q_gap")),
                    fmt_number(row.get("test_active_clusters")),
                    fmt_number(row.get("test_max_cluster_frac")),
                    row.get("source_dir", "NA"),
                ]
            )
        lines.append(
            markdown_table(
                ["Dataset", "rho", "Backbone", "Variant", "Seed", "Epoch", "Acc", "NMI", "ARI", "Pair AUC", "Pair AP", "Q gap", "Active clusters", "Max cluster frac", "Source"],
                rows,
            )
        )

    lines.extend(["", "## Collapse / Incomplete / Failed Runs", ""])
    if issues.empty:
        lines.append("No collapse, incomplete, or failed runs detected by the configured checks.")
    else:
        rows = []
        for _, row in issues.iterrows():
            rows.append(
                [
                    row.get("issue_type", "NA"),
                    row.get("dataset", "NA"),
                    fmt_number(row.get("rho")),
                    row.get("seed", "NA"),
                    row.get("variant", "NA"),
                    row.get("backbone", "NA"),
                    row.get("last_epoch", "NA"),
                    row.get("expected_epochs", "NA"),
                    row.get("source_dir", "NA"),
                ]
            )
        lines.append(
            markdown_table(
                ["Issue", "Dataset", "rho", "Seed", "Variant", "Backbone", "Last epoch", "Expected", "Source"],
                rows,
            )
        )

    lines.extend(["", "## Recommended Paper Candidates", ""])
    if best.empty:
        lines.append("No candidates available.")
    else:
        candidate = best.sort_values(["dataset", "rho", "backbone", "test_acc_hungarian"], ascending=[True, True, True, False], na_position="last")
        rows = []
        for _, row in candidate.groupby(["dataset", "rho", "backbone"], dropna=False).head(3).iterrows():
            rows.append(
                [
                    row.get("dataset", "NA"),
                    fmt_number(row.get("rho")),
                    row.get("backbone", "NA"),
                    row.get("variant", "NA"),
                    row.get("seed", "NA"),
                    row.get("epoch", "NA"),
                    fmt_number(row.get("test_acc_hungarian")),
                    fmt_number(row.get("test_nmi")),
                    fmt_number(row.get("test_ari")),
                    fmt_number(row.get("test_pair_auc")),
                    fmt_number(row.get("test_pair_ap")),
                    fmt_number(row.get("test_q_gap")),
                    row.get("source_dir", "NA"),
                ]
            )
        lines.append(markdown_table(["Dataset", "rho", "Backbone", "Variant", "Seed", "Epoch", "Acc", "NMI", "ARI", "Pair AUC", "Pair AP", "Q gap", "Source"], rows))

    lines.append("")
    return "\n".join(lines)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect PU-MCL experiment results from output directories.")
    parser.add_argument("--roots", nargs="+", default=["outputs"], help="Root directories to scan recursively.")
    parser.add_argument("--output-dir", default="outputs/result_collection", help="Directory for collected result tables.")
    parser.add_argument("--expected-epochs", type=int, default=None, help="Expected final epoch for completeness checks.")
    parser.add_argument("--include-metrics", dest="include_metrics", action="store_true", default=True)
    parser.add_argument("--no-include-metrics", dest="include_metrics", action="store_false")
    parser.add_argument("--verbose", action="store_true", help="Print each scanned run directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    roots = [Path(root) for root in args.roots]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = discover_run_dirs(roots)
    if args.verbose:
        for run_dir in run_dirs:
            print(f"[scan] {run_dir}")

    summary_frames: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []
    for run_dir, artifacts in run_dirs.items():
        path_meta = infer_from_path(run_dir)
        config_meta = read_run_metadata(run_dir, artifacts)
        if "summary.csv" in artifacts:
            summary_frames.append(read_csv_safe(artifacts["summary.csv"], path_meta, config_meta, run_dir))
        if args.include_metrics and "metrics.csv" in artifacts:
            metric_frames.append(read_csv_safe(artifacts["metrics.csv"], path_meta, config_meta, run_dir))

    all_summaries = normalize_types(pd.concat(summary_frames, ignore_index=True, sort=False)) if summary_frames else pd.DataFrame(columns=CORE_FIELDS)
    all_metrics = normalize_types(pd.concat(metric_frames, ignore_index=True, sort=False)) if metric_frames else pd.DataFrame(columns=CORE_FIELDS)
    final_df = build_final_results(all_metrics, all_summaries)
    final_df = normalize_types(ensure_core_fields(final_df))
    mean_std = aggregate_conditions(final_df)
    best = best_by_condition(final_df)
    available_runs = build_available_runs(run_dirs)
    issues = build_issues(run_dirs, all_metrics, final_df, args.expected_epochs)
    report = build_report(all_summaries, all_metrics, final_df, mean_std, best, issues)

    outputs = {
        "all_summaries.csv": all_summaries,
        "all_metrics.csv": all_metrics,
        "final_epoch_results.csv": final_df,
        "mean_std_by_condition.csv": mean_std,
        "best_by_condition.csv": best,
        "failed_or_incomplete_runs.csv": issues,
        "available_runs.csv": available_runs,
    }
    for filename, df in outputs.items():
        save_csv(df, output_dir / filename)
    report_path = output_dir / "result_report.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"Scanned {len(run_dirs)} run directories.")
    print(f"Found {len(summary_frames)} summary.csv files.")
    print(f"Found {len(metric_frames)} metrics.csv files.")
    print(f"Saved result collection to: {output_dir.resolve()}")
    for filename in [*outputs.keys(), "result_report.md"]:
        print(f"  - {(output_dir / filename).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
