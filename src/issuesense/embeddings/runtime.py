"""Offline float32 CLS embedding runtime for the two pinned dense and hybrid evaluation models."""

from __future__ import annotations

import importlib
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from issuesense.embeddings.registry import ModelSpec, get_models_dir, verify_model_files
from issuesense.errors import IssueSenseError


@dataclass
class ModelRuntime:
    spec: ModelSpec
    tokenizer: Any
    model: Any
    device: str
    load_seconds: float

    def token_lengths(self, texts: Sequence[str], *, batch_size: int = 256) -> np.ndarray:
        lengths: list[int] = []
        for start in range(0, len(texts), batch_size):
            encoded = self.tokenizer(
                list(texts[start : start + batch_size]),
                truncation=False,
                padding=False,
                verbose=False,
            )
            lengths.extend(len(ids) for ids in encoded["input_ids"])
        return np.asarray(lengths, dtype=np.int64)

    def embed(self, texts: Sequence[str], *, budget: int, batch_size: int = 8) -> np.ndarray:
        """Embed in caller order; the returned array is float32 and L2-normalised."""

        if not texts:
            return np.empty((0, self.spec.dimensions), dtype=np.float32)
        if not 0 < budget <= 8192:
            raise IssueSenseError("embedding budget is not supported")
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")

        # Stable order is retained: sorting is caller's responsibility for speed.
        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            encoded = self.tokenizer(
                list(texts[start : start + batch_size]),
                truncation=True,
                max_length=budget,
                padding=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state[:, 0].float()
                normalized = functional.normalize(hidden, dim=1).cpu().numpy()
            if not np.isfinite(normalized).all():
                raise IssueSenseError("embedding produced a non-finite vector")
            outputs.append(np.asarray(normalized, dtype=np.float32))
        return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


def _mps_available() -> bool:
    """Return whether this machine has a usable Mac MPS device."""

    try:
        torch = importlib.import_module("torch")
    except Exception:
        return False
    return bool(torch.backends.mps.is_available())


def resolve_device(requested: str | None = None) -> str:
    """Resolve ``auto``/``None`` to mps or cpu; an explicit choice wins."""

    choice = requested
    if choice is None:
        choice = os.environ.get("ISSUESENSE_DENSE_DEVICE", "").strip() or None
    if choice is None or choice.lower() == "auto":
        return "mps" if _mps_available() else "cpu"
    choice = choice.lower()
    if choice not in {"cpu", "mps"}:
        raise IssueSenseError("dense device must be auto, cpu or mps")
    if choice == "mps" and not _mps_available():
        raise IssueSenseError("MPS was requested but is not available")
    return choice


def load_runtime(spec: ModelSpec, *, device: str | None = None) -> ModelRuntime:
    """Verify local files, then load the tokenizer/model offline with no remote code."""

    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    AutoModel = transformers.AutoModel
    AutoTokenizer = transformers.AutoTokenizer

    started = time.perf_counter()
    verify_model_files(get_models_dir(), spec)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    device = resolve_device(device)
    model_dir = get_models_dir() / spec.folder
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    )
    model.eval()
    model.to(device)
    return ModelRuntime(
        spec=spec,
        tokenizer=tokenizer,
        model=model,
        device=device,
        load_seconds=time.perf_counter() - started,
    )


def get_device(name: str) -> str:
    return resolve_device(name)
