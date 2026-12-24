from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from sqlalchemy import insert
from sqlalchemy.engine import Engine

from issuesense.contracts import IndexStatus
from issuesense.embeddings.product import build_product_dense, product_index_root
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.runtime import ModelRuntime
from issuesense.embeddings.texts import clean, document_text
from issuesense.models import Issue, Repository
from issuesense.retrieval import dense as dense_module
from issuesense.retrieval.dense import DenseRetriever

REPO = "org/repo"
SETTING = DENSE_SETTINGS[0]
T0 = datetime(2025, 1, 1, tzinfo=UTC)


class _Runtime:
    device = "cpu"

    def __init__(self, query_vector: np.ndarray, *, token_length: int = 1) -> None:
        self.query_vector = query_vector.astype(np.float32, copy=False)
        self.token_length = token_length
        self.length_texts: list[list[str]] = []
        self.embed_texts: list[list[str]] = []

    def token_lengths(self, texts: Sequence[str], *, batch_size: int = 256) -> np.ndarray:
        self.length_texts.append(list(texts))
        return np.full(len(texts), self.token_length, dtype=np.int64)

    def embed(self, texts: Sequence[str], *, budget: int, batch_size: int = 8) -> np.ndarray:
        self.embed_texts.append(list(texts))
        return np.stack([self.query_vector for _ in texts]).astype(np.float32)


def _seed(engine: Engine, count: int) -> None:
    with engine.begin() as connection:
        repository_id = connection.execute(
            insert(Repository)
            .values(node_id="R", owner="org", name="repo")
            .returning(Repository.id)
        ).scalar_one()
        for number in range(1, count + 1):
            text = document_text(f"alpha title {number}", f"alpha body {number}")
            connection.execute(
                insert(Issue).values(
                    repository_id=repository_id,
                    node_id=f"I{number}",
                    number=number,
                    title=f"alpha title {number}",
                    body=f"alpha body {number}",
                    state="OPEN",
                    created_at=T0,
                    updated_at=T0,
                    url="https://example.test",
                    title_recovery="unchanged",
                    body_recovery="unchanged",
                    content_digest=hashlib.sha256(text.encode()).hexdigest(),
                    last_seen_at=T0,
                )
            )


def _ready_retriever(
    engine: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime: _Runtime,
    vectors: dict[str, np.ndarray],
) -> DenseRetriever:
    def embed(batch: Sequence[str]) -> np.ndarray:
        return np.stack([vectors[str(text)] for text in batch]).astype(np.float32)

    root = tmp_path / "product"
    build_product_dense(engine, REPO, SETTING, embed, index_root=root, batch_size=2)
    monkeypatch.setattr(dense_module, "verify_model_files", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        dense_module,
        "load_runtime",
        lambda spec, *, device=None: cast(ModelRuntime, runtime),
    )
    retriever = DenseRetriever(
        engine,
        SETTING,
        index_root=product_index_root(REPO, root),
        models_dir=root,
        device="cpu",
    )
    assert retriever.wait_until_ready(REPO, timeout=5).status is IndexStatus.READY
    return retriever


def _query_vector() -> np.ndarray:
    value = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
    value[0] = 1.0
    return value


def _vector_for_alpha(number: int) -> np.ndarray:
    return _query_vector()


def _seed_search_vectors(engine: Engine, count: int = 2) -> dict[str, np.ndarray]:
    _seed(engine, count)
    return {
        document_text(f"alpha title {number}", f"alpha body {number}"): _vector_for_alpha(number)
        for number in range(1, count + 1)
    }


def test_dense_search_ties_go_to_lower_issue_number(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = _seed_search_vectors(clean_db)
    runtime = _Runtime(_query_vector())
    retriever = _ready_retriever(clean_db, tmp_path, monkeypatch, runtime, vectors)
    result = retriever.search(REPO, "alpha query", limit=2)
    assert [item.issue.number for item in result.items] == [1, 2]
    assert [item.rank for item in result.items] == [1, 2]


def test_dense_search_rounds_scores_to_six_decimals_before_sort(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(clean_db, 2)
    vectors: dict[str, np.ndarray] = {}
    for number, score in ((1, np.float32(0.1234561)), (2, np.float32(0.1234564))):
        vector = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
        vector[0] = score
        vector[1] = np.sqrt(np.float32(1.0) - score * score)
        vectors[document_text(f"alpha title {number}", f"alpha body {number}")] = vector
    assert np.round(np.float32(0.1234561), 6) == np.round(np.float32(0.1234564), 6)
    runtime = _Runtime(_query_vector())
    retriever = _ready_retriever(clean_db, tmp_path, monkeypatch, runtime, vectors)
    result = retriever.search(REPO, "alpha query", limit=2)
    # Raw scores would put issue 2 first; after the required 6-decimal rounding
    # all are equal and the lower issue number wins.
    assert [item.issue.number for item in result.items] == [1, 2]


def test_dense_search_returns_the_node_id_of_the_same_issue(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = _seed_search_vectors(clean_db, 3)
    runtime = _Runtime(_query_vector())
    retriever = _ready_retriever(clean_db, tmp_path, monkeypatch, runtime, vectors)
    result = retriever.search(REPO, "alpha query", limit=3)
    assert [(item.issue.number, item.issue.node_id) for item in result.items] == [
        (1, "I1"),
        (2, "I2"),
        (3, "I3"),
    ]


def test_dense_search_cleans_the_query_before_token_length_and_embedding(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = _seed_search_vectors(clean_db)
    runtime = _Runtime(_query_vector())
    retriever = _ready_retriever(clean_db, tmp_path, monkeypatch, runtime, vectors)
    query = "alpha <!-- hidden --> #123 beta"
    expected = clean(query)
    assert expected != query.strip()
    retriever.search(REPO, query, limit=1)
    assert runtime.length_texts == [[expected]]
    assert runtime.embed_texts == [[expected]]


def test_dense_search_sets_query_truncated_from_the_model_token_count(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = _seed_search_vectors(clean_db)
    runtime = _Runtime(_query_vector(), token_length=SETTING.budget + 1)
    retriever = _ready_retriever(clean_db, tmp_path, monkeypatch, runtime, vectors)
    result = retriever.search(REPO, "alpha query", limit=1)
    assert result.query_truncated is True
