from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from issuesense.embeddings.index import (
    DenseIndexError,
    build_dense_index,
    index_directory,
    load_dense_index,
)
from issuesense.embeddings.registry import ModelFile, ModelSpec, verify_model_files
from issuesense.errors import IssueSenseError
from issuesense.evaluation.r2b import choose_setting_from_metric, cross_select, rrf_fuse


def _config() -> dict[str, object]:
    return {
        "schema": "issuesense-dense-index-v1",
        "model": "invented/model",
        "revision": "rev",
        "file_hashes": {"model.safetensors": "a" * 64},
        "budget": 512,
        "cleaning_version": "r2a-bm25-clean-v1",
        "pooling": "cls",
        "normalisation": "l2",
        "number_type": "float32",
        "text_digest": "sha256-utf8-v1",
        "dimensions": 2,
    }


def _texts() -> dict[str, str]:
    return {
        hashlib.sha256(f"text-{index}".encode()).hexdigest(): f"text-{index}" for index in range(8)
    }


def _embed(texts: Sequence[str]) -> np.ndarray:
    rows = []
    for text in texts:
        number = int(text.split("-")[1])
        rows.append([np.cos(number), np.sin(number)])
    values = np.asarray(rows, dtype=np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def test_build_resume_restore_and_repeated_identical(tmp_path: Path) -> None:
    config = _config()
    texts = _texts()
    calls: list[list[str]] = []

    def interrupted(batch: Sequence[str]) -> np.ndarray:
        calls.append(list(batch))
        if len(calls) == 3:
            raise RuntimeError("simulated interruption")
        return _embed(list(batch))

    with pytest.raises(RuntimeError):
        build_dense_index(tmp_path, config, texts, interrupted, batch_size=2)
    assert not (index_directory(tmp_path, config) / "manifest.json").exists()
    seen_on_resume: list[list[str]] = []

    def resumed(batch: Sequence[str]) -> np.ndarray:
        seen_on_resume.append(list(batch))
        return _embed(list(batch))

    first = build_dense_index(tmp_path, config, texts, resumed, batch_size=2)
    # Only the texts not completed before the interruption are embedded now.
    assert sum(len(batch) for batch in seen_on_resume) == 4
    restored = load_dense_index(tmp_path, config)
    assert restored.text_digests == first.text_digests
    assert np.array_equal(restored.vectors, first.vectors)
    again = build_dense_index(
        tmp_path, config, texts, lambda batch: _embed(list(batch)), batch_size=2
    )
    assert np.array_equal(again.vectors, first.vectors)


def test_manifest_and_vector_mismatch_are_refused(tmp_path: Path) -> None:
    config = _config()
    texts = _texts()
    build_dense_index(tmp_path, config, texts, _embed, batch_size=2)
    manifest_path = index_directory(tmp_path, config) / "manifest.json"
    original = manifest_path.read_text()

    manifest = json.loads(original)
    manifest["vector_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DenseIndexError, match="hash"):
        load_dense_index(tmp_path, config)

    manifest = json.loads(original)
    manifest["dimensions"] = 3
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DenseIndexError, match="dimensions"):
        load_dense_index(tmp_path, config)

    manifest_path.write_text("{not json")
    with pytest.raises(DenseIndexError, match="invalid"):
        load_dense_index(tmp_path, config)

    manifest_path.write_text(original)
    changed = {**config, "revision": "other"}
    with pytest.raises(DenseIndexError):
        load_dense_index(tmp_path, changed)
    changed = {**config, "budget": 2048}
    with pytest.raises(DenseIndexError):
        load_dense_index(tmp_path, changed)
    changed = {**config, "cleaning_version": "other-clean-v1"}
    with pytest.raises(DenseIndexError):
        load_dense_index(tmp_path, changed)


def test_missing_vector_and_wrong_model_file_hash(tmp_path: Path) -> None:
    config = _config()
    texts = _texts()
    index = build_dense_index(tmp_path, config, texts, _embed, batch_size=2)
    with pytest.raises(DenseIndexError, match="required text"):
        index.require_vector("not stored")

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    payload = b"invented"
    (model_dir / "model.safetensors").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    spec = ModelSpec(
        key="invented",
        repository="invented/model",
        revision="rev",
        folder="model",
        dimensions=2,
        licence="Apache-2.0",
        files=(ModelFile("model.safetensors", len(payload), digest),),
    )
    root = tmp_path / "models"
    root.mkdir()
    (root / "SHA256SUMS").write_text(f"{digest}  model/model.safetensors\n")
    folder = root / "model"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(payload)
    assert verify_model_files(root, spec)
    (folder / "model.safetensors").write_bytes(b"inventeD")
    with pytest.raises(IssueSenseError, match="hash"):
        verify_model_files(root, spec)


def test_rrf_by_hand_depth_union_and_ties() -> None:
    # Depth 2 limits each list to ranks 1 and 2.
    assert rrf_fuse([10, 20, 30], [20, 10, 40], k=20, depth=2) == [10, 20]
    # A number present only in the dense list still receives its dense term.
    assert rrf_fuse([7], [8], k=20, depth=50) == [7, 8]
    # The two equal 1/(20+1) scores tie, so lower number wins.
    assert rrf_fuse([10], [20], k=20, depth=100) == [10, 20]
    # A rank beyond depth contributes nothing.
    assert 30 not in rrf_fuse([10, 20, 30], [20, 10], k=20, depth=2)


def test_d8_choices_use_only_other_labels_and_wrong_mix_differs() -> None:
    # Invented metric tables: uv prefers BM25 0, ruff prefers BM25 1.
    bm25 = {
        "uv": {0: {"hit_at_5": 1.0, "mrr_at_10": 0.5}, 1: {"hit_at_5": 0.0, "mrr_at_10": 0.0}},
        "ruff": {0: {"hit_at_5": 0.0, "mrr_at_10": 0.0}, 1: {"hit_at_5": 1.0, "mrr_at_10": 0.5}},
    }
    assert cross_select(bm25) == {"uv": 1, "ruff": 0}
    assert choose_setting_from_metric(bm25["uv"]) == 0
    assert cross_select(bm25)["uv"] != 0  # using own label would change the mix

    dense = {
        "uv": {0: {"hit_at_5": 1.0, "mrr_at_10": 0.0}, 1: {"hit_at_5": 0.0, "mrr_at_10": 0.0}},
        "ruff": {0: {"hit_at_5": 0.0, "mrr_at_10": 0.0}, 1: {"hit_at_5": 1.0, "mrr_at_10": 0.0}},
    }
    hybrid = {
        "uv": {0: {"hit_at_5": 1.0, "mrr_at_10": 0.0}, 1: {"hit_at_5": 0.0, "mrr_at_10": 0.0}},
        "ruff": {0: {"hit_at_5": 0.0, "mrr_at_10": 0.0}, 1: {"hit_at_5": 1.0, "mrr_at_10": 0.0}},
    }
    hybrid_choices = {
        0: {"dense": 0, "k": 20, "depth": 50},
        1: {"dense": 1, "k": 60, "depth": 100},
    }
    before_bm25 = cross_select(bm25)
    before = (cross_select(dense), cross_select(hybrid))
    # Change every number in uv's own tables arbitrarily: choices used for uv
    # (which come from ruff) must not change, for dense, k, depth or any mix.
    for index in dense["uv"]:
        dense["uv"][index]["hit_at_5"] = 0.0
        dense["uv"][index]["mrr_at_10"] = 9.0
    for index in hybrid["uv"]:
        hybrid["uv"][index]["hit_at_5"] = 0.0
        hybrid["uv"][index]["mrr_at_10"] = 9.0
    for index in bm25["uv"]:
        bm25["uv"][index]["hit_at_5"] = 0.0
        bm25["uv"][index]["mrr_at_10"] = 9.0
    after = (cross_select(dense), cross_select(hybrid))
    assert cross_select(bm25)["uv"] == before_bm25["uv"]
    assert before[0]["uv"] == after[0]["uv"]
    assert before[1]["uv"] == after[1]["uv"]
    assert before[0]["uv"] == 1
    assert before[1]["uv"] == 1
    assert cross_select(dense)["ruff"] == 0
    assert cross_select(hybrid)["ruff"] == 0
    assert hybrid_choices[before[1]["uv"]] == {"dense": 1, "k": 60, "depth": 100}


def test_rrf_equal_sums_are_a_tie_after_12_decimal_rounding() -> None:
    # Two distinct rank pairs both sum to exactly 13/210, but the two float
    # sums differ in the last bits.  Rounding to 12 decimals makes them a tie;
    # the lower issue number must then win (20 before 30).
    bm25 = [1000 + index for index in range(50)]
    dense = [2000 + index for index in range(50)]
    bm25[0] = 20
    bm25[9] = 30
    dense[49] = 20
    dense[14] = 30
    assert rrf_fuse(bm25, dense, k=20, depth=100)[:2] == [20, 30]


def test_rrf_ranks_are_one_based() -> None:
    # With 1-based ranks both sums are exactly 1/12, so 20 beats 30 on the
    # number tie.  Starting ranks at zero gives 30 the larger weight instead.
    fill = [100, 101, 102, 103, 104, 105, 106, 107]
    dense = [30, fill[0], fill[1], 20, fill[2], fill[3], fill[4], fill[5]]
    bm25 = [fill[0], fill[1], fill[2], 20, fill[3], fill[4], fill[5], 30]
    order = rrf_fuse(bm25, dense, k=20, depth=100)
    assert order.index(20) < order.index(30)
