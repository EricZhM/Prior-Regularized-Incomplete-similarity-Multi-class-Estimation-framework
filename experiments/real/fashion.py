from __future__ import annotations
import csv
import json
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.model_selection import train_test_split
from .io_utils import atomic_csv, atomic_json, file_sha256
REQUIRED_COLUMNS = (
    "image", "item_ID", "category1", "category2", "category3",
    "color", "description", "text",
)
TARGET_FIELD = "category2"
IDENTITY_PATTERN = re.compile(
    r"^(?P<prefix>.+)_id_(?P<numeric_id>\d{8})_"
    r"(?P<shot_group>\d{2})_(?P<view_number>\d+)_(?P<view_name>[A-Za-z][A-Za-z0-9_-]*)$"
)
MANIFEST_FIELDS = (
    "split", "split_index", "source_row", "parquet_row", "image_id", "raw_item_ID",
    "product_id", "target_field", "target_value", "label_0_k", "parquet_file",
)


@dataclass(frozen=True)
class ParsedIdentity:
    product_id: str
    prefix: str
    numeric_id: str
    shot_group: str
    view_number: str
    view_name: str


@dataclass(frozen=True)
class PreparedManifest:
    split: str
    source_row: np.ndarray
    parquet_row: np.ndarray
    image_id: tuple[str, ...]
    product_id: tuple[str, ...]
    labels_evaluation_only: np.ndarray
    target_value: tuple[str, ...]
    parquet_file: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.image_id)


def discover_parquet_files(data_root: Path) -> list[Path]:
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(
            f"DeepFashion root does not exist: {root}. Download explicitly with: "
            "huggingface-cli download Marqo/deepfashion-inshop --repo-type dataset "
            f"--local-dir {root}"
        )
    files = sorted(path for path in root.rglob("*.parquet") if path.is_file())
    if not files:
        raise FileNotFoundError(
            f"No Parquet files found below {root}. Download explicitly with: "
            "huggingface-cli download Marqo/deepfashion-inshop --repo-type dataset "
            f"--local-dir {root}"
        )
    return files


def parse_item_id(value: str) -> ParsedIdentity | None:
    match = IDENTITY_PATTERN.fullmatch(str(value))
    if match is None:
        return None
    fields = match.groupdict()
    # Preserve the full directory/category prefix: numeric IDs are not assumed globally unique.
    product_id = f"{fields['prefix']}_id_{fields['numeric_id']}"
    return ParsedIdentity(product_id=product_id, **fields)


def _import_parquet() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("Reading DeepFashion Parquet requires pyarrow (pip install pyarrow)") from error
    return pq


def _metadata_with_source(files: list[Path]) -> tuple[dict[str, list[Any]], list[str], list[int], list[int]]:
    pq = _import_parquet()
    columns = [column for column in REQUIRED_COLUMNS if column != "image"]
    merged = {column: [] for column in columns}
    source_files: list[str] = []
    source_rows: list[int] = []
    parquet_rows: list[int] = []
    global_row = 0
    for path in files:
        table = pq.read_table(path, columns=columns)
        values = table.to_pydict()
        count = table.num_rows
        for column in columns:
            merged[column].extend(values[column])
        source_files.extend([str(path.resolve())] * count)
        source_rows.extend(range(global_row, global_row + count))
        parquet_rows.extend(range(count))
        global_row += count
    return merged, source_files, source_rows, parquet_rows


def prepare_dataset(data_root: Path, output_dir: Path, seed: int = 1) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prepared_files = (
        output / "train_manifest.csv", output / "test_manifest.csv",
        output / "natural_relations.npz", output / "class_prior.json",
        output / "prepare_summary.json",
    )
    if all(path.exists() for path in prepared_files):
        summary = json.loads((output / "prepare_summary.json").read_text(encoding="utf-8"))
        if summary.get("status") != "PASS" or summary.get("split_seed") != seed:
            raise RuntimeError("Existing prepared data has incompatible metadata; choose a new output directory")
        return summary
    if any(path.exists() for path in prepared_files):
        raise RuntimeError("Partial prepared-data outputs exist; refusing to overwrite")
    files = discover_parquet_files(data_root)
    values, source_files, source_rows, parquet_rows = _metadata_with_source(files)
    parsed = [parse_item_id(str(value)) for value in values["item_ID"]]
    if any(value is None for value in parsed):
        raise AssertionError("Invalid product image identifier")
    products = [value.product_id for value in parsed if value is not None]
    categories = [str(value).strip() for value in values[TARGET_FIELD]]
    class_names = sorted(set(categories))
    expected_classes = [
        "blouses", "cardigans", "denim", "dresses", "graphic", "jackets",
        "leggings", "pants", "rompers", "shirts", "shorts", "skirts",
        "suiting", "sweaters", "sweatshirts", "tees",
    ]
    if class_names != expected_classes:
        raise ValueError("Dataset categories do not match the fixed 16-class experiment")
    class_to_label = {name: index for index, name in enumerate(class_names)}
    labels = np.asarray([class_to_label[name] for name in categories], dtype=np.int64)
    product_to_rows: dict[str, list[int]] = defaultdict(list)
    for row, product in enumerate(products):
        product_to_rows[product].append(row)
    item_ids = sorted(product_to_rows)
    item_labels = []
    for product in item_ids:
        observed = {labels[row] for row in product_to_rows[product]}
        if len(observed) != 1:
            raise AssertionError(f"Product category conflict: {product}")
        item_labels.append(next(iter(observed)))
    train_items, test_items = train_test_split(
        np.asarray(item_ids), test_size=0.2, random_state=seed,
        shuffle=True, stratify=np.asarray(item_labels),
    )
    train_set, test_set = set(train_items.tolist()), set(test_items.tolist())
    if train_set.intersection(test_set):
        raise AssertionError("Product leakage between train and test")
    split_rows = {
        "train": [row for row, product in enumerate(products) if product in train_set],
        "test": [row for row, product in enumerate(products) if product in test_set],
    }
    manifests: dict[str, list[dict[str, Any]]] = {}
    for split, rows in split_rows.items():
        manifests[split] = [
            {
                "split": split, "split_index": split_index, "source_row": source_rows[row],
                "parquet_row": parquet_rows[row],
                "image_id": values["item_ID"][row], "raw_item_ID": values["item_ID"][row],
                "product_id": products[row], "target_field": TARGET_FIELD,
                "target_value": categories[row], "label_0_k": int(labels[row]),
                "parquet_file": source_files[row],
            }
            for split_index, row in enumerate(rows)
        ]
        atomic_csv(output / f"{split}_manifest.csv", manifests[split], MANIFEST_FIELDS)

    train_rows = split_rows["train"]
    train_local = {global_row: index for index, global_row in enumerate(train_rows)}
    train_product_rows: dict[str, list[int]] = defaultdict(list)
    for global_row in train_rows:
        train_product_rows[products[global_row]].append(train_local[global_row])
    edge_i: list[int] = []
    edge_j: list[int] = []
    for members in train_product_rows.values():
        for offset, first in enumerate(members):
            for second in members[offset + 1:]:
                edge_i.append(first); edge_j.append(second)
    edge_i_np = np.asarray(edge_i, dtype=np.int64)
    edge_j_np = np.asarray(edge_j, dtype=np.int64)
    train_image_ids = np.asarray([values["item_ID"][row] for row in train_rows])
    relation_path = output / "natural_relations.npz"
    if relation_path.exists():
        raise FileExistsError(f"Refusing to overwrite prepared relations: {relation_path}")
    np.savez_compressed(
        relation_path, size=np.int64(len(train_rows)), edge_i=edge_i_np, edge_j=edge_j_np,
        image_ids=train_image_ids,
    )
    train_labels = labels[train_rows]
    test_labels = labels[split_rows["test"]]
    class_counts = np.bincount(train_labels, minlength=len(class_names))
    pi = class_counts.astype(np.float64) / len(train_rows)
    n_same = int(np.sum(class_counts * (class_counts - 1) // 2))
    pair_total = len(train_rows) * (len(train_rows) - 1) // 2
    degree = np.bincount(np.concatenate((edge_i_np, edge_j_np)), minlength=len(train_rows))
    per_class_products: dict[str, int] = {}
    per_class_relations: dict[str, int] = {}
    for label, name in enumerate(class_names):
        selected_products = [
            product for product, rows in train_product_rows.items()
            if train_labels[rows[0]] == label
        ]
        per_class_products[name] = len(selected_products)
        per_class_relations[name] = int(sum(
            len(train_product_rows[product]) * (len(train_product_rows[product]) - 1) // 2
            for product in selected_products
        ))
    summary = {
        "status": "PASS",
        "target_field": TARGET_FIELD,
        "K": len(class_names), "class_names": class_names,
        "split_seed": seed, "split_rule": "80/20 stratified product-identity split",
        "train_images": len(train_rows), "test_images": len(split_rows["test"]),
        "train_products": len(train_set), "test_products": len(test_set),
        "train_test_product_intersection": 0,
        "train_class_counts": class_counts.tolist(),
        "test_class_counts": np.bincount(test_labels, minlength=len(class_names)).tolist(),
        "class_prior": pi.tolist(),
        "natural_positive_relations": len(edge_i_np),
        "average_positive_degree": 2.0 * len(edge_i_np) / len(train_rows),
        "zero_degree_train_instances": int(np.count_nonzero(degree == 0)),
        "zero_degree_train_fraction": float(np.mean(degree == 0)),
        "connected_components": len(train_product_rows),
        "maximum_component_size": max(map(len, train_product_rows.values())),
        "N_same": n_same, "total_unordered_pairs": pair_total,
        "w_plus": len(edge_i_np) / pair_total,
        "p_same": n_same / pair_total,
        "rho_model": len(edge_i_np) / n_same,
        "lambda_prior": 5.0 * len(edge_i_np) / n_same,
        "rho_interpretation": (
            "Effective PRIME working-model reveal rate only; product-group relations are clustered "
            "and are not independent Bernoulli reveals."
        ),
        "per_class_train_products": per_class_products,
        "per_class_natural_relations": per_class_relations,
        "relations_sha256": file_sha256(relation_path),
        "integrity": {
            "unique_train_image_ids": len(set(train_image_ids.tolist())) == len(train_rows),
            "unique_test_image_ids": len({values['item_ID'][row] for row in split_rows['test']}) == len(split_rows["test"]),
            "no_product_leakage": not train_set.intersection(test_set),
            "relations_have_no_self_pairs": bool(np.all(edge_i_np < edge_j_np)),
            "relations_unique": len(set(zip(edge_i_np.tolist(), edge_j_np.tolist()))) == len(edge_i_np),
            "relations_within_product": bool(all(
                products[train_rows[i]] == products[train_rows[j]] for i, j in zip(edge_i_np, edge_j_np)
            )),
            "labels_not_used_to_construct_relations": True,
        },
    }
    if not all(summary["integrity"].values()):
        raise AssertionError(f"Prepared-data integrity failure: {summary['integrity']}")
    atomic_json(output / "class_prior.json", {
        "target_field": TARGET_FIELD, "class_names": class_names,
        "train_class_counts": class_counts.tolist(), "pi": pi.tolist(),
    })
    atomic_json(output / "prepare_summary.json", summary)
    return summary


def load_prepared_manifest(path: Path, split: str) -> PreparedManifest:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row["split"] != split for row in rows):
        raise ValueError(f"Invalid or empty {split} manifest: {path}")
    if [int(row["split_index"]) for row in rows] != list(range(len(rows))):
        raise AssertionError(f"Non-contiguous split_index in {path}")
    return PreparedManifest(
        split=split,
        source_row=np.asarray([int(row["source_row"]) for row in rows], dtype=np.int64),
        parquet_row=np.asarray([int(row["parquet_row"]) for row in rows], dtype=np.int64),
        image_id=tuple(row["image_id"] for row in rows),
        product_id=tuple(row["product_id"] for row in rows),
        labels_evaluation_only=np.asarray([int(row["label_0_k"]) for row in rows], dtype=np.int64),
        target_value=tuple(row["target_value"] for row in rows),
        parquet_file=tuple(row["parquet_file"] for row in rows),
    )


def _uniform_unique_ranks(population: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Exact uniform subset by exchangeable iid proposals, without allocating O(population)."""
    if not 0 <= count <= population:
        raise ValueError(f"Cannot sample {count} unique ranks from population {population}")
    if count == 0:
        return np.empty(0, dtype=np.int64)
    # The unique set of iid uniform proposals is exchangeable over population ranks.
    # Conditional on its size, it is a uniform subset; selecting a uniform count-subset
    # therefore gives every population pair the same marginal inclusion probability.
    proposal_count = max(count + 32, int(np.ceil(count * 1.02)))
    unique = np.unique(rng.integers(0, population, size=proposal_count, dtype=np.int64))
    while len(unique) < count:
        missing = count - len(unique)
        extra = rng.integers(0, population, size=max(64, missing * 2), dtype=np.int64)
        unique = np.unique(np.concatenate((unique, extra)))
    chosen = rng.choice(unique, size=count, replace=False, shuffle=False).astype(np.int64, copy=False)
    chosen.sort()
    return chosen


def _unrank_pairs(n: int, ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of lexicographic unordered-pair rank for 0 <= i < j < n."""
    ranks = np.asarray(ranks, dtype=np.int64)
    if np.any(ranks < 0) or np.any(ranks >= n * (n - 1) // 2):
        raise ValueError("Pair rank outside class population")
    discriminant = (2 * n - 1) ** 2 - 8.0 * ranks.astype(np.float64)
    first = np.floor(((2 * n - 1) - np.sqrt(discriminant)) / 2.0).astype(np.int64)
    prefix = first * (2 * n - first - 1) // 2
    too_high = prefix > ranks
    while np.any(too_high):
        first[too_high] -= 1
        prefix = first * (2 * n - first - 1) // 2
        too_high = prefix > ranks
    next_prefix = (first + 1) * (2 * n - first - 2) // 2
    too_low = next_prefix <= ranks
    while np.any(too_low):
        first[too_low] += 1
        prefix = first * (2 * n - first - 1) // 2
        next_prefix = (first + 1) * (2 * n - first - 2) // 2
        too_low = next_prefix <= ranks
    second = first + 1 + (ranks - prefix)
    return first, second


def sample_uniform_same_class_pairs(
    labels: np.ndarray, count: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Uniformly sample distinct pairs from the union of all same-class pair populations."""
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or len(labels) < 2 or labels.min(initial=0) < 0:
        raise ValueError("labels must be a nonnegative one-dimensional array")
    classes = int(labels.max()) + 1
    members = [np.flatnonzero(labels == label) for label in range(classes)]
    class_pairs = np.asarray([len(value) * (len(value) - 1) // 2 for value in members], dtype=np.int64)
    cumulative = np.cumsum(class_pairs, dtype=np.int64)
    n_same = int(cumulative[-1])
    ranks = _uniform_unique_ranks(n_same, int(count), np.random.default_rng(seed))
    rank_classes = np.searchsorted(cumulative, ranks, side="right")
    starts = np.concatenate((np.asarray([0], dtype=np.int64), cumulative[:-1]))
    local_ranks = ranks - starts[rank_classes]
    edge_i = np.empty(len(ranks), dtype=np.int64)
    edge_j = np.empty(len(ranks), dtype=np.int64)
    for label in range(classes):
        selected = np.flatnonzero(rank_classes == label)
        if not len(selected):
            continue
        local_i, local_j = _unrank_pairs(len(members[label]), local_ranks[selected])
        edge_i[selected] = members[label][local_i]
        edge_j[selected] = members[label][local_j]
    if np.any(edge_i >= edge_j) or not np.all(labels[edge_i] == labels[edge_j]):
        raise AssertionError("Same-class rank decoding failed")
    codes = edge_i * np.int64(len(labels)) + edge_j
    if len(np.unique(codes)) != len(codes):
        raise AssertionError("Uniform same-class sample contains duplicate pairs")
    return edge_i, edge_j, rank_classes.astype(np.int64), n_same


def prepare_dense50(
    base_output_dir: Path, output_dir: Path, target_degree: float, seed: int,
) -> dict[str, Any]:
    if target_degree != 50:
        raise ValueError("The controlled DeepFashion protocol fixes target_positive_degree=50")
    base = Path(base_output_dir); output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    final_files = (
        output / "train_manifest.csv", output / "test_manifest.csv", output / "class_prior.json",
        output / "revealed_relations.npz", output / "relation_statistics.json",
        output / "construction_config.json", output / "prepare_summary.json",
    )
    if all(path.exists() for path in final_files):
        existing = json.loads((output / "prepare_summary.json").read_text(encoding="utf-8"))
        if existing.get("target_positive_degree") != target_degree or existing.get("construction_seed") != seed:
            raise RuntimeError("Existing dense50 preparation is incompatible")
        return existing
    if any(path.exists() for path in final_files):
        raise RuntimeError("Partial dense50 preparation exists; refusing to overwrite")
    train = load_prepared_manifest(base / "train_manifest.csv", "train")
    test = load_prepared_manifest(base / "test_manifest.csv", "test")
    prior = json.loads((base / "class_prior.json").read_text(encoding="utf-8"))
    labels = train.labels_evaluation_only
    k = len(prior["pi"])
    counts = np.bincount(labels, minlength=k)
    expected_pi = counts.astype(np.float64) / len(labels)
    pi = np.asarray(prior["pi"], dtype=np.float64)
    if len(pi) != k or np.any(pi < 0) or not np.isclose(pi.sum(), 1.0) or not np.array_equal(pi, expected_pi):
        raise AssertionError("Oracle prior is not the exact training-label aggregate")
    target_m = int(round(len(train) * target_degree / 2.0))
    edge_i, edge_j, edge_classes, n_same = sample_uniform_same_class_pairs(labels, target_m, seed)
    if target_m > n_same:
        raise AssertionError("Requested revealed relations exceed N_same")
    degree = np.bincount(np.concatenate((edge_i, edge_j)), minlength=len(train))
    codes = edge_i * np.int64(len(train)) + edge_j
    products = np.asarray(train.product_id)
    within_item = products[edge_i] == products[edge_j]
    class_relations = np.bincount(edge_classes, minlength=k)
    total_pairs = len(train) * (len(train) - 1) // 2
    rho = target_m / n_same
    relation_path = output / "revealed_relations.npz"
    np.savez_compressed(
        relation_path, size=np.int64(len(train)), edge_i=edge_i, edge_j=edge_j,
        image_ids=np.asarray(train.image_id), construction_seed=np.int64(seed),
        target_positive_degree=np.float64(target_degree), sampling="uniform_global_same_class_pair_rank",
    )
    for name in ("train_manifest.csv", "test_manifest.csv", "class_prior.json"):
        shutil.copy2(base / name, output / name)
    statistics = {
        "status": "PASS", "n": len(train), "K": k,
        "class_names": prior["class_names"], "class_counts": counts.tolist(),
        "N_same": n_same, "M": target_m,
        "target_positive_degree": target_degree,
        "actual_positive_degree": 2.0 * target_m / len(train),
        "rho_effective": rho, "rho_model": rho, "lambda_prior": 5.0 * rho,
        "w_plus": target_m / total_pairs, "p_same": n_same / total_pairs,
        "class_prior": pi.tolist(),
        "zero_degree_nodes": int(np.count_nonzero(degree == 0)),
        "zero_degree_fraction": float(np.mean(degree == 0)),
        "minimum_degree": int(degree.min()), "mean_degree": float(degree.mean()),
        "median_degree": float(np.median(degree)), "maximum_degree": int(degree.max()),
        "per_class_relation_counts": {
            prior["class_names"][label]: int(class_relations[label]) for label in range(k)
        },
        "within_item_relations": int(np.count_nonzero(within_item)),
        "cross_item_same_class_relations": int(np.count_nonzero(~within_item)),
        "duplicate_relations": int(len(codes) - len(np.unique(codes))),
        "invalid_relations": int(np.count_nonzero(
            (edge_i < 0) | (edge_j >= len(train)) | (edge_i >= edge_j) | (labels[edge_i] != labels[edge_j])
        )),
        "train_test_product_intersection": len(set(train.product_id).intersection(test.product_id)),
        "sampling_statement": (
            "Fixed-size sampling without replacement is not independent Bernoulli revelation, "
            "but every true same-class training pair has equal marginal inclusion probability M/N_same."
        ),
        "relation_sha256": file_sha256(relation_path),
    }
    if (
        statistics["M"] != target_m or statistics["duplicate_relations"] != 0
        or statistics["invalid_relations"] != 0 or statistics["actual_positive_degree"] != target_degree
        or statistics["train_test_product_intersection"] != 0
    ):
        raise AssertionError(f"Dense50 relation audit failed: {statistics}")
    construction = {
        "experiment_version": "E7_DeepFashion_Dense50_v1",
        "relation_source": "offline true training category2 labels",
        "candidate_population": "all unordered same-class training image pairs",
        "sampling": "uniform fixed-size without replacement via global same-class pair ranks",
        "target_positive_degree": target_degree, "M_formula": "round(n * target_positive_degree / 2)",
        "seed": seed, "labels_available_to_training": False,
        "unrevealed_definition": "Omega_n minus S+; not a different-class label",
    }
    summary = {
        "status": "PASS", "relation_version": "dense50_controlled_same_class",
        "target_field": "category2", "K": k, "class_names": prior["class_names"],
        "split_seed": 1, "construction_seed": seed, "target_positive_degree": target_degree,
        "train_images": len(train), "test_images": len(test),
        "train_products": len(set(train.product_id)), "test_products": len(set(test.product_id)),
        "train_test_product_intersection": 0, "train_class_counts": counts.tolist(),
        "class_prior": pi.tolist(), "natural_positive_relations": target_m,
        "revealed_relations": target_m, "average_positive_degree": statistics["actual_positive_degree"],
        "zero_degree_train_instances": statistics["zero_degree_nodes"],
        "zero_degree_train_fraction": statistics["zero_degree_fraction"],
        "N_same": n_same, "total_unordered_pairs": total_pairs,
        "w_plus": statistics["w_plus"], "p_same": statistics["p_same"],
        "rho_model": rho, "lambda_prior": 5.0 * rho,
        "relations_sha256": statistics["relation_sha256"],
        "integrity": {
            "K_model_equals_K_true": k == len(set(labels.tolist())),
            "prior_matches_train_counts": np.array_equal(pi, expected_pi),
            "no_product_leakage": True, "relations_all_true_same_class": statistics["invalid_relations"] == 0,
            "relations_unique": statistics["duplicate_relations"] == 0,
            "relations_no_self_pairs": bool(np.all(edge_i < edge_j)),
            "relation_count_exact": len(edge_i) == target_m,
            "training_relation_sampler_label_free": True,
        },
    }
    if not all(summary["integrity"].values()):
        raise AssertionError(f"Dense50 preparation integrity failed: {summary['integrity']}")
    atomic_json(output / "relation_statistics.json", statistics)
    atomic_json(output / "construction_config.json", construction)
    atomic_json(output / "prepare_summary.json", summary)
    return summary
