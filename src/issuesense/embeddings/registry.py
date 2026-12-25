"""Pinned dense and hybrid evaluation models and their local file evidence."""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from issuesense.config import load_settings, parse_dotenv
from issuesense.errors import IssueSenseError


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repository: str
    revision: str
    folder: str
    dimensions: int
    licence: str
    files: tuple[ModelFile, ...]

    def file_hashes(self) -> dict[str, str]:
        return {item.name: item.sha256 for item in self.files}


_MODEL_FILES = {
    "granite": (
        (
            "1_Pooling/config.json",
            191,
            "7fae3727656cff4a760964a58f1e4b31695c97c75d2e26346df32a87d494bbca",
        ),
        ("config.json", 1315, "154518e6452854eb11123ce433d165f2773437aa0f36935d2204249b2c327198"),
        (
            "model.safetensors",
            95332048,
            "dcbfaf2ee50d358763cbc0c08e5b045ecbf6aeb02dc0e86ffb910029bf9ebb5f",
        ),
        (
            "special_tokens_map.json",
            694,
            "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
        ),
        (
            "tokenizer.json",
            3583228,
            "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
        ),
        (
            "tokenizer_config.json",
            20836,
            "c16f1b07f93d05be753ec0acf8cb511d895a8bdb09669f6b156df81e3f96c2eb",
        ),
    ),
    "gte": (
        (
            "1_Pooling/config.json",
            297,
            "4bf279dd9204db673304cab6e7db8448f427412a0d87f04c3e19f1de55dd98cd",
        ),
        ("config.json", 1184, "8ba54dc3d35d7194f5178a4194b649f146753e02dabd22bdca5c5cbac15069ed"),
        (
            "model.safetensors",
            298041568,
            "3e85899d5728cb7de79781c0c3acfb91ccef9f875f1f7e0b3c9f3dd4b6a724ba",
        ),
        (
            "special_tokens_map.json",
            694,
            "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
        ),
        (
            "tokenizer.json",
            3583228,
            "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
        ),
        (
            "tokenizer_config.json",
            20867,
            "9654072f7c873161814043cf08cb5ed72f71d0b935abcd4e267935cb34352c21",
        ),
    ),
}

MODEL_SPECS: dict[str, ModelSpec] = {
    "granite": ModelSpec(
        key="granite",
        repository="ibm-granite/granite-embedding-small-english-r2",
        revision="2ab6fa8ea2d674564defd37171ae19079b864b33",
        folder="granite-embedding-small-english-r2",
        dimensions=384,
        licence="Apache-2.0",
        files=tuple(
            ModelFile(name, size, sha256) for name, size, sha256 in _MODEL_FILES["granite"]
        ),
    ),
    "gte": ModelSpec(
        key="gte",
        repository="Alibaba-NLP/gte-modernbert-base",
        revision="e7f32e3c00f91d699e8c43b53106206bcc72bb22",
        folder="gte-modernbert-base",
        dimensions=768,
        licence="Apache-2.0",
        files=tuple(ModelFile(name, size, sha256) for name, size, sha256 in _MODEL_FILES["gte"]),
    ),
}


@dataclass(frozen=True)
class DenseSetting:
    index: int
    model: str
    budget: int

    @property
    def model_spec(self) -> ModelSpec:
        return MODEL_SPECS[self.model]


DENSE_SETTINGS: tuple[DenseSetting, ...] = (
    DenseSetting(0, "granite", 512),
    DenseSetting(1, "granite", 2048),
    DenseSetting(2, "gte", 512),
    DenseSetting(3, "gte", 2048),
)


def get_models_dir() -> Path:
    direct = os.environ.get("ISSUESENSE_MODELS_DIR")
    if direct:
        return Path(direct)
    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        raise IssueSenseError("ISSUESENSE_MODELS_DIR is not configured")
    value = parse_dotenv(env_path).get("ISSUESENSE_MODELS_DIR", "").strip()
    if not value:
        raise IssueSenseError("ISSUESENSE_MODELS_DIR is not configured")
    return Path(value)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_files(models_dir: Path, spec: ModelSpec) -> tuple[ModelFile, ...]:
    """Verify every allowed file by size, hash and the supplied SHA256SUMS."""

    folder = models_dir / spec.folder
    if not folder.is_dir():
        raise IssueSenseError("model directory is missing")
    actual_names = sorted(
        item.relative_to(folder).as_posix() for item in folder.rglob("*") if item.is_file()
    )
    if actual_names != sorted(item.name for item in spec.files):
        raise IssueSenseError("model directory does not contain exactly the pinned files")
    sums_path = models_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise IssueSenseError("model SHA256SUMS is missing")
    lines = [line.strip() for line in sums_path.read_text().splitlines() if line.strip()]
    supplied: dict[str, str] = {}
    for line in lines:
        digest, _, name = line.partition(" ")
        name = name.strip()
        if not digest or not name:
            raise IssueSenseError("model SHA256SUMS is malformed")
        supplied[name] = digest
    for item in spec.files:
        path = folder / item.name
        if path.stat().st_size != item.size:
            raise IssueSenseError("model file size mismatch")
        if supplied.get(f"{spec.folder}/{item.name}") != item.sha256:
            raise IssueSenseError("model SHA256SUMS does not match the pinned files")
        if _hash_file(path) != item.sha256:
            raise IssueSenseError("model file hash mismatch")
    return spec.files


def library_versions() -> dict[str, str]:
    """Return the library versions used for vectors, without importing torch eagerly."""

    import importlib.metadata

    values = {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    for name in ("torch", "transformers", "safetensors", "numpy"):
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = "not-installed"
    return values


def _settings_with_eval_url() -> str:
    return load_settings().evaluation_database_url
