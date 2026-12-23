from __future__ import annotations
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from torchvision import transforms
from .finetune import PixelCache
from .fashion import PreparedManifest
from .relations import NaturalRelations
from .io_utils import atomic_json
def _ids_hash(values: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8")); digest.update(b"\0")
    return digest.hexdigest()


def prepare_pixel_cache(
    manifest: PreparedManifest, cache_dir: Path, data_root: Path | None = None,
) -> tuple[PixelCache, dict[str, Any]]:
    """Materialize deterministic pixels, never features, from embedded Parquet images."""
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("DeepFashion pixel loading requires pyarrow") from error
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    pixel_path = cache / f"{manifest.split}_resize256_centercrop224_uint8.npy"
    metadata_path = cache / f"{manifest.split}_image_ids.json"
    expected_hash = _ids_hash(manifest.image_id)
    if pixel_path.exists() or metadata_path.exists():
        if not (pixel_path.exists() and metadata_path.exists()):
            raise RuntimeError(f"Incomplete pixel cache; refusing overwrite: {pixel_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("count") != len(manifest) or metadata.get("image_ids_sha256") != expected_hash:
            raise RuntimeError(f"Pixel cache/image manifest mismatch: {pixel_path}")
    else:
        temporary = pixel_path.with_name(pixel_path.name + f".tmp.{os.getpid()}.npy")
        output = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.uint8, shape=(len(manifest), 3, 224, 224),
        )
        transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.PILToTensor()])
        by_file: dict[str, list[tuple[int, int]]] = {}
        resolved_paths: dict[str, str] = {}
        for split_index, (path, row) in enumerate(zip(manifest.parquet_file, manifest.parquet_row)):
            if path not in resolved_paths:
                source = Path(path)
                if not source.is_file():
                    if data_root is None:
                        raise FileNotFoundError(f"Manifest Parquet file is unavailable: {source}")
                    candidates = sorted(Path(data_root).rglob(source.name))
                    candidates = [candidate for candidate in candidates if candidate.is_file()]
                    if len(candidates) != 1:
                        raise RuntimeError(
                            f"Cannot uniquely remap manifest Parquet file {source.name!r} "
                            f"under {Path(data_root)}; candidates={candidates}"
                        )
                    source = candidates[0]
                    print(f"[pixel-cache] remapped {path} -> {source}", flush=True)
                resolved_paths[path] = str(source.resolve())
            by_file.setdefault(resolved_paths[path], []).append((int(row), split_index))
        done = 0
        started = time.perf_counter()
        for path, requests in sorted(by_file.items()):
            images = pq.read_table(path, columns=["image"])["image"].to_pylist()
            for parquet_row, split_index in requests:
                record = images[parquet_row]
                if not record or not record.get("bytes"):
                    raise RuntimeError(f"Missing required image bytes: {path} row={parquet_row}")
                try:
                    with Image.open(io.BytesIO(record["bytes"])) as image:
                        output[split_index] = transform(image.convert("RGB")).numpy()
                except Exception as error:
                    raise RuntimeError(f"Failed image decode: {path} row={parquet_row}") from error
                done += 1
                if done == 1 or done == len(manifest) or done % 500 == 0:
                    elapsed = time.perf_counter() - started
                    print(
                        f"[pixel-cache][{manifest.split}] {done}/{len(manifest)} "
                        f"elapsed={elapsed:.1f}s", flush=True,
                    )
        output.flush(); del output
        os.replace(temporary, pixel_path)
        atomic_json(metadata_path, {
            "split": manifest.split, "count": len(manifest),
            "image_ids_sha256": expected_hash, "feature_cache": False,
            "preprocessing": ["Resize(256)", "CenterCrop(224)", "PILToTensor uint8"],
        })
    array = np.load(pixel_path, mmap_mode="r", allow_pickle=False)
    return PixelCache(array, manifest, pixel_path), {
        "path": str(pixel_path.resolve()), "shape": list(array.shape), "dtype": str(array.dtype),
        "image_ids_sha256": expected_hash, "feature_cache": False,
    }


def load_relations(path: Path, manifest: PreparedManifest) -> NaturalRelations:
    with np.load(path, allow_pickle=False) as values:
        size = int(values["size"])
        edge_i = values["edge_i"].astype(np.int64)
        edge_j = values["edge_j"].astype(np.int64)
        image_ids = tuple(values["image_ids"].astype(str).tolist())
    if size != len(manifest) or image_ids != manifest.image_id:
        raise AssertionError("DeepFashion relations/manifest alignment mismatch")
    codes = np.sort(edge_i * np.int64(size) + edge_j)
    if np.any(edge_i >= edge_j) or len(np.unique(codes)) != len(codes):
        raise AssertionError("Invalid DeepFashion natural relations")
    if Path(path).name == "natural_relations.npz":
        products = np.asarray(manifest.product_id)
        if not np.all(products[edge_i] == products[edge_j]):
            raise AssertionError("Natural relation crosses product identity")
    return NaturalRelations(size, edge_i, edge_j, codes)
