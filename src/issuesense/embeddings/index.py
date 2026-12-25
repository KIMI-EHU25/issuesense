"""Dense index configs, on-disk manifests and resumable vector storage."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from issuesense.embeddings.registry import DenseSetting, ModelSpec
from issuesense.embeddings.texts import CLEANING_VERSION, TEXT_DIGEST_VERSION, text_digest
from issuesense.errors import IssueSenseError


class DenseIndexError(IssueSenseError):
    """The dense index or manifest cannot be used."""


INDEX_SCHEMA = "issuesense-dense-index-v1"
POOLING = "cls"
NORMALISATION = "l2"
NUMBER_TYPE = "float32"
MANIFEST_NAME = "manifest.json"
PENDING_MANIFEST_NAME = "manifest.pending.json"
VECTOR_FILE = "vectors.npy"
BUILDING_NAME = "BUILDING.json"
PARTS_DIR = "parts"
_EMBEDDINGS_ROOT = Path("data/embeddings")


def dense_index_config(setting: DenseSetting, spec: ModelSpec) -> dict[str, Any]:
    if setting.model_spec is not spec:
        raise DenseIndexError("dense setting and model spec do not agree")
    return {
        "schema": INDEX_SCHEMA,
        "model": spec.repository,
        "revision": spec.revision,
        "file_hashes": spec.file_hashes(),
        "budget": setting.budget,
        "cleaning_version": CLEANING_VERSION,
        "pooling": POOLING,
        "normalisation": NORMALISATION,
        "number_type": NUMBER_TYPE,
        "text_digest": TEXT_DIGEST_VERSION,
        "dimensions": spec.dimensions,
    }


def index_key_for_config(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def index_directory(index_root: Path, config: Mapping[str, Any]) -> Path:
    return index_root / index_key_for_config(config)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
        temporary = Path(handle.name)
    os.replace(temporary, path)


@dataclass
class DenseIndex:
    config: dict[str, Any]
    index_key: str
    text_digests: tuple[str, ...]
    vectors: np.ndarray

    def __post_init__(self) -> None:
        if self.vectors.dtype != np.float32:
            raise DenseIndexError("dense vectors must be float32")
        if self.vectors.ndim != 2:
            raise DenseIndexError("dense vectors must be a two-dimensional array")
        dimensions = int(self.config["dimensions"])
        if self.vectors.shape != (len(self.text_digests), dimensions):
            raise DenseIndexError("dense vector shape does not match manifest")
        if len(set(self.text_digests)) != len(self.text_digests):
            raise DenseIndexError("dense manifest has duplicate text digests")
        self._rows = {digest: row for row, digest in enumerate(self.text_digests)}

    def row_for_text(self, text: str) -> int | None:
        return self._rows.get(text_digest(text))

    def vector_for_text(self, text: str) -> np.ndarray | None:
        row = self.row_for_text(text)
        return None if row is None else cast(np.ndarray, self.vectors[row])

    def require_vector(self, text: str) -> np.ndarray:
        row = self.row_for_text(text)
        if row is None:
            raise DenseIndexError("a required text has no dense vector")
        return cast(np.ndarray, self.vectors[row])


def load_dense_index(index_root: Path, config: Mapping[str, Any]) -> DenseIndex:
    """Load and fully verify an index against the expected config."""

    key = index_key_for_config(config)
    directory = index_root / key
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise DenseIndexError("dense index manifest not found")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DenseIndexError("dense index manifest is invalid") from exc
    if not isinstance(manifest, dict):
        raise DenseIndexError("dense index manifest is invalid")
    if manifest.get("schema") != INDEX_SCHEMA:
        raise DenseIndexError("dense index manifest schema mismatch")
    if manifest.get("index_key") != key or manifest.get("config") != dict(config):
        raise DenseIndexError("dense index manifest config mismatch")
    if manifest.get("dimensions") != config["dimensions"]:
        raise DenseIndexError("dense index dimensions mismatch")

    digests = manifest.get("text_digests")
    if not isinstance(digests, list) or not all(isinstance(item, str) for item in digests):
        raise DenseIndexError("dense index text digests are invalid")
    if manifest.get("text_count") != len(digests) or manifest.get("vector_count") != len(digests):
        raise DenseIndexError("dense index count mismatch")
    vectors_path = directory / str(manifest.get("vector_file", VECTOR_FILE))
    if not vectors_path.is_file():
        raise DenseIndexError("dense index vector file is missing")
    if _sha256_file(vectors_path) != manifest.get("vector_sha256"):
        raise DenseIndexError("dense index vector hash mismatch")
    try:
        vectors = np.load(vectors_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise DenseIndexError("dense index vector file is invalid") from exc
    if vectors.dtype != np.float32:
        raise DenseIndexError("dense index vector dtype mismatch")
    if vectors.shape != (len(digests), int(config["dimensions"])):
        raise DenseIndexError("dense index vector shape mismatch")
    if not np.isfinite(vectors).all():
        raise DenseIndexError("dense index contains a non-finite vector")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if len(norms) and np.max(np.abs(norms - 1.0)) > 0.0001:
        raise DenseIndexError("dense index vectors are not unit length")
    return DenseIndex(
        config=dict(config),
        index_key=key,
        text_digests=tuple(digests),
        vectors=vectors,
    )


def _part_file(directory: Path, digests: Sequence[str]) -> Path:
    token = hashlib.sha256("\n".join(digests).encode()).hexdigest()[:16]
    return directory / PARTS_DIR / f"part-{token}.npz"


def _read_part(path: Path, dimensions: int) -> tuple[list[str], np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as data:
            digests = [str(item) for item in data["digests"].tolist()]
            vectors = np.asarray(data["vectors"])
    except (OSError, ValueError, KeyError) as exc:
        raise DenseIndexError("dense index part is invalid") from exc
    if vectors.dtype != np.float32 or vectors.shape != (len(digests), dimensions):
        raise DenseIndexError("dense index part has the wrong shape or dtype")
    return digests, vectors


def _write_part(
    directory: Path, digests: Sequence[str], vectors: np.ndarray, dimensions: int
) -> None:
    if vectors.dtype != np.float32 or vectors.shape != (len(digests), dimensions):
        raise DenseIndexError("embedder returned the wrong vector shape or dtype")
    path = _part_file(directory, digests)
    temp = path.with_suffix(".tmp.npz")
    np.savez(
        temp,
        digests=np.asarray(digests, dtype="<U64"),
        vectors=vectors.astype(np.float32, copy=False),
    )
    os.replace(temp, path)


EmbedFn = Callable[[Sequence[str]], np.ndarray]


def build_dense_index(
    index_root: Path,
    config: Mapping[str, Any],
    texts: Mapping[str, str],
    embed: EmbedFn,
    *,
    batch_size: int = 8,
    precomputed: DenseIndex | None = None,
    precomputed_digests: set[str] | None = None,
    sort_key: Callable[[str], int] | None = None,
    allow_changed_texts: bool = False,
    force: bool = False,
    publish: bool = True,
) -> DenseIndex:
    """Build/resume an index. ``texts`` maps digest -> text, never persisted."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if set(texts) != {text_digest(text) for text in texts.values()}:
        raise DenseIndexError("text mapping keys are not their SHA-256 digests")
    key = index_key_for_config(config)
    directory = index_root / key
    dimensions = int(config["dimensions"])
    if (directory / MANIFEST_NAME).is_file():
        existing = load_dense_index(index_root, config)
        if set(existing.text_digests) == set(texts) and not force:
            if not publish:
                (directory / PENDING_MANIFEST_NAME).unlink(missing_ok=True)
            return existing
        if set(existing.text_digests) != set(texts) and not allow_changed_texts:
            raise DenseIndexError("existing dense index covers different texts")

    directory.mkdir(parents=True, exist_ok=True)
    (directory / PARTS_DIR).mkdir(exist_ok=True)
    _write_json_atomic(
        directory / BUILDING_NAME,
        {
            "schema": INDEX_SCHEMA,
            "index_key": key,
            "config": dict(config),
            "text_count": len(texts),
            "status": "building",
        },
    )

    ordered = sorted(texts, key=sort_key) if sort_key is not None else sorted(texts)
    done: dict[str, np.ndarray] = {}
    if precomputed is not None:
        if precomputed.vectors.shape[1] != dimensions:
            raise DenseIndexError("precomputed index has the wrong dimensions")
        allowed_precomputed = (
            set(precomputed.text_digests) if precomputed_digests is None else precomputed_digests
        )
        for digest in ordered:
            if digest in allowed_precomputed:
                row = precomputed.row_for_text(texts[digest])
                if row is not None:
                    done[digest] = precomputed.vectors[row]

    for path in sorted((directory / PARTS_DIR).glob("part-*.npz")):
        part_digests, part_vectors = _read_part(path, dimensions)
        for digest, vector in zip(part_digests, part_vectors, strict=True):
            if digest not in texts:
                if allow_changed_texts:
                    # An earlier build stopped and the issue changed since then.
                    continue
                raise DenseIndexError("dense part contains an unrequested text digest")
            if digest in done:
                if not np.array_equal(done[digest], vector):
                    raise DenseIndexError("dense part conflicts with an existing vector")
                continue
            done[digest] = vector

    missing = [digest for digest in ordered if digest not in done]
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        batch_vectors = np.asarray(embed([texts[digest] for digest in batch]), dtype=np.float32)
        if batch_vectors.shape != (len(batch), dimensions):
            raise DenseIndexError("embedder returned the wrong vector shape or dtype")
        _write_part(directory, batch, batch_vectors, dimensions)
        for digest, vector in zip(batch, batch_vectors, strict=True):
            done[digest] = vector

    vectors = np.stack([done[digest] for digest in ordered]).astype(np.float32, copy=False)
    fd, temp_name = tempfile.mkstemp(dir=directory, prefix=".vectors-", suffix=".npy")
    os.close(fd)
    temp = Path(temp_name)
    np.save(temp, vectors)
    vector_sha256 = _sha256_file(temp)
    vector_name = f"vectors-{vector_sha256}.npy"
    vector_path = directory / vector_name
    os.replace(temp, vector_path)
    manifest = {
        "schema": INDEX_SCHEMA,
        "index_key": key,
        "config": dict(config),
        "dimensions": dimensions,
        "text_count": len(ordered),
        "vector_count": len(ordered),
        "text_digests": ordered,
        "vector_file": vector_name,
        "vector_sha256": vector_sha256,
    }
    if publish:
        _write_json_atomic(directory / MANIFEST_NAME, manifest)
        building = directory / BUILDING_NAME
        if building.exists():
            building.unlink()
        parts = directory / PARTS_DIR
        if parts.exists():
            shutil.rmtree(parts)
        _remove_unused_vector_files(directory, vector_name)
        return load_dense_index(index_root, config)
    _write_json_atomic(directory / PENDING_MANIFEST_NAME, manifest)
    return DenseIndex(
        config=dict(config),
        index_key=key,
        text_digests=tuple(ordered),
        vectors=vectors,
    )


def _remove_unused_vector_files(directory: Path, live_name: str) -> None:
    """Delete vector files of earlier or stopped builds; the live manifest names one file."""

    for pattern in ("vectors*.npy", ".vectors-*.npy"):
        for path in directory.glob(pattern):
            if path.name != live_name:
                path.unlink(missing_ok=True)


def publish_dense_index(index_root: Path, config: Mapping[str, Any]) -> DenseIndex:
    """Atomically switch to a fully built pending manifest and clean its staging files."""

    directory = index_root / index_key_for_config(config)
    pending = directory / PENDING_MANIFEST_NAME
    if not pending.is_file():
        raise DenseIndexError("pending dense index manifest is missing")
    os.replace(pending, directory / MANIFEST_NAME)
    building = directory / BUILDING_NAME
    if building.exists():
        building.unlink()
    parts = directory / PARTS_DIR
    if parts.exists():
        shutil.rmtree(parts)
    live = load_dense_index(index_root, config)
    manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    _remove_unused_vector_files(directory, str(manifest["vector_file"]))
    return live


__all__ = [
    "BUILDING_NAME",
    "INDEX_SCHEMA",
    "DenseIndex",
    "DenseIndexError",
    "build_dense_index",
    "dense_index_config",
    "index_directory",
    "index_key_for_config",
    "load_dense_index",
    "publish_dense_index",
]
