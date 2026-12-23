from __future__ import annotations
import csv
import tarfile
import shutil
from typing import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import os
import numpy as np
REQUIRED_MANIFEST_COLUMNS = {'image_locator', 'image_id', 'source_category_id', 'species', 'label_0_9', 'observationID', 'split'}
@dataclass(frozen=True)
class Manifest:
    split: str
    image_locator: tuple[str, ...]
    image_id: tuple[str, ...]
    observation_id: tuple[str, ...]
    labels_evaluation_only: np.ndarray

    def __len__(self) -> int:
        return len(self.image_id)

    @property
    def archive_paths(self) -> tuple[str, ...]:
        return tuple(f"DF20_300/{Path(item).stem}.jpg" for item in self.image_locator)


def load_manifest(path: Path, split: str) -> Manifest:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_MANIFEST_COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks columns: {sorted(missing)}")
        rows = list(reader)
    if any(row["split"] != split for row in rows):
        raise AssertionError(f"{path} contains rows outside split={split}")
    return Manifest(
        split=split,
        image_locator=tuple(row["image_locator"] for row in rows),
        image_id=tuple(row["image_id"] for row in rows),
        observation_id=tuple(row["observationID"] for row in rows),
        labels_evaluation_only=np.asarray([int(row["label_0_9"]) for row in rows], dtype=np.int64),
    )
def _resolve_under_root(root: Path, archive_path: str) -> Path:
    relative = Path(*PurePosixPath(archive_path).parts)
    candidates = (root / relative, root / relative.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def materialize_images(
    manifests: tuple[Manifest, Manifest], image_root: Path | None,
    archive: Path | None, cache_dir: Path,
) -> dict[str, Path]:
    expected = {item for manifest in manifests for item in manifest.archive_paths}
    resolved: dict[str, Path] = {}
    if image_root is not None:
        resolved = {item: _resolve_under_root(image_root, item) for item in expected}
        missing = [item for item, path in resolved.items() if not path.is_file()]
        if not missing:
            return resolved
    if archive is None or not archive.is_file():
        raise FileNotFoundError("Images are incomplete under --image-root and --data-archive is unavailable")
    extracted_root = cache_dir / "selected_images"
    resolved = {item: extracted_root / Path(*PurePosixPath(item).parts) for item in expected}
    missing = {item for item, path in resolved.items() if not path.is_file()}
    if missing:
        print(f"Extracting {len(missing)} selected images from {archive} ...", flush=True)
        with tarfile.open(archive, "r:gz") as tar:
            members: dict[str, tarfile.TarInfo] = {}
            for member in tar:
                normalized = member.name.replace("\\", "/").lstrip("./")
                if normalized in missing:
                    if normalized in members:
                        raise AssertionError(f"Duplicate archive member: {normalized}")
                    members[normalized] = member
            absent = missing.difference(members)
            if absent:
                raise FileNotFoundError(f"Archive lacks {len(absent)} required files; first={sorted(absent)[0]}")
            for index, name in enumerate(sorted(missing), 1):
                destination = resolved[name]
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(members[name])
                if source is None:
                    raise OSError(f"Could not read archive member {name}")
                temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
                with source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                os.replace(temporary, destination)
                if index == 1 or index == len(missing) or index % 250 == 0:
                    print(f"Image cache: {index}/{len(missing)}", flush=True)
    return resolved
