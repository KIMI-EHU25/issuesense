from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.embeddings.index import dense_index_config, index_directory, load_dense_index
from issuesense.embeddings.product import build_product_dense, product_index_root
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.texts import document_text, text_digest
from issuesense.evaluation.search import content_fingerprint_repository
from issuesense.models import EmbeddingIndex, Issue, IssueEmbedding, Repository

REPO = "org/repo"
SETTING = DENSE_SETTINGS[0]
T0 = datetime(2025, 1, 1, tzinfo=UTC)


def _seed(engine: Engine) -> dict[str, int]:
    with engine.begin() as connection:
        repository_id = connection.execute(
            insert(Repository)
            .values(node_id="R", owner="org", name="repo")
            .returning(Repository.id)
        ).scalar_one()
        ids: dict[str, int] = {}
        for number, title, body in (
            (1, "alpha title", "alpha body"),
            (2, "beta title", "beta body"),
            (3, "gamma title", "gamma body"),
        ):
            ids[str(number)] = int(
                connection.execute(
                    insert(Issue)
                    .values(
                        repository_id=repository_id,
                        node_id=f"I{number}",
                        number=number,
                        title=title,
                        body=body,
                        state="OPEN",
                        created_at=T0,
                        updated_at=T0,
                        url="https://example.test",
                        title_recovery="unchanged",
                        body_recovery="unchanged",
                        content_digest=hashlib.sha256(title.encode()).hexdigest(),
                        last_seen_at=T0,
                    )
                    .returning(Issue.id)
                ).scalar_one()
            )
        return ids


def _embedder() -> tuple[Callable[[Sequence[str]], np.ndarray], list[list[str]]]:
    calls: list[list[str]] = []

    def embed(batch: Sequence[str]) -> np.ndarray:
        calls.append(list(batch))
        rows = []
        for text in batch:
            row = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
            row[int(hashlib.sha256(text.encode()).hexdigest(), 16) % len(row)] = 1.0
            rows.append(row)
        return np.stack(rows)

    return embed, calls


def test_product_build_is_incremental_and_drops_changed_or_deleted_vectors(
    clean_db: Engine, tmp_path: Path
) -> None:
    ids = _seed(clean_db)
    embed, calls = _embedder()
    root = tmp_path / "product"
    first = build_product_dense(clean_db, REPO, SETTING, embed, index_root=root, batch_size=2)
    assert first.issue_count == 3
    assert first.unique_texts == 3
    assert first.new_or_changed_texts == 3
    assert first.db_rows_written == 3
    assert sum(len(batch) for batch in calls) == 3
    config = dense_index_config(SETTING, SETTING.model_spec)
    built = load_dense_index(product_index_root(REPO, root), config)
    assert len(built.text_digests) == 3
    with Session(clean_db) as session:
        assert session.query(IssueEmbedding).count() == 3
        row = session.query(EmbeddingIndex).one()
        assert row.status == "ready"
        assert row.issue_count == 3
        assert row.content_fingerprint == content_fingerprint_repository(clean_db, REPO).fingerprint

    before_calls = len(calls)
    second = build_product_dense(clean_db, REPO, SETTING, embed, index_root=root, batch_size=2)
    assert second.already_complete is True
    assert second.new_or_changed_texts == 0
    assert not calls[before_calls:]
    assert second.db_rows_written == 0

    with clean_db.begin() as connection:
        connection.execute(
            update(Issue)
            .where(Issue.id == ids["1"])
            .values(title="alpha changed", content_digest="a" * 64)
        )
        connection.execute(delete(Issue).where(Issue.id == ids["2"]))
        connection.execute(
            insert(Issue).values(
                repository_id=connection.scalar(
                    select(Repository.id).where(
                        Repository.owner == "org", Repository.name == "repo"
                    )
                ),
                node_id="I4",
                number=4,
                title="delta title",
                body="delta body",
                state="OPEN",
                created_at=T0,
                updated_at=T0,
                url="https://example.test",
                title_recovery="unchanged",
                body_recovery="unchanged",
                content_digest=hashlib.sha256(b"delta").hexdigest(),
                last_seen_at=T0,
            )
        )
    calls.clear()
    third = build_product_dense(clean_db, REPO, SETTING, embed, index_root=root, batch_size=1)
    new_texts = {text for batch in calls for text in batch}
    assert new_texts == {
        document_text("alpha changed", "alpha body"),
        document_text("delta title", "delta body"),
    }
    assert third.new_or_changed_texts == 2
    assert third.reused_texts == 1
    assert third.db_rows_written == 3
    rebuilt = load_dense_index(product_index_root(REPO, root), config)
    old_alpha = text_digest(document_text("alpha title", "alpha body"))
    old_beta = text_digest(document_text("beta title", "beta body"))
    assert old_alpha not in rebuilt.text_digests
    assert old_beta not in rebuilt.text_digests
    with Session(clean_db) as session:
        had_number_two = session.query(Issue).filter_by(number=2).one_or_none()
        assert had_number_two is None
        stored = session.query(IssueEmbedding).all()
        assert len(stored) == 3
        assert {row.text_digest for row in stored} == set(rebuilt.text_digests)


def test_product_build_resumes_after_interruption(clean_db: Engine, tmp_path: Path) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    calls: list[list[str]] = []

    def failing(batch: Sequence[str]) -> np.ndarray:
        calls.append(list(batch))
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")
        row = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
        row[0] = 1.0
        return np.stack([row for _ in batch])

    with pytest.raises(RuntimeError):
        build_product_dense(clean_db, REPO, SETTING, failing, index_root=root, batch_size=1)
    with Session(clean_db) as session:
        assert session.query(EmbeddingIndex).one().status == "building"
    resumed: list[list[str]] = []

    def embed(batch: Sequence[str]) -> np.ndarray:
        resumed.append(list(batch))
        row = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
        row[0] = 1.0
        return np.stack([row for _ in batch])

    result = build_product_dense(clean_db, REPO, SETTING, embed, index_root=root, batch_size=1)
    assert sum(len(batch) for batch in resumed) == 2
    assert result.new_or_changed_texts == 3
    config = dense_index_config(SETTING, SETTING.model_spec)
    assert len(load_dense_index(product_index_root(REPO, root), config).text_digests) == 3
    with Session(clean_db) as session:
        # two DB rows were inserted by the interrupted attempt?  They are
        # only written after the index succeeds, so there were none yet.
        assert session.query(EmbeddingIndex).one().status == "ready"
        assert session.query(IssueEmbedding).count() == 3
    assert not (index_directory(product_index_root(REPO, root), config) / "BUILDING.json").exists()


def test_product_build_counts_issues_not_unique_texts(clean_db: Engine, tmp_path: Path) -> None:
    ids = _seed(clean_db)
    with clean_db.begin() as connection:
        connection.execute(
            update(Issue)
            .where(Issue.id == ids["3"])
            .values(
                title="beta title",
                body="beta body",
                content_digest=hashlib.sha256(b"beta title").hexdigest(),
            )
        )
    embed, _calls = _embedder()
    result = build_product_dense(
        clean_db, REPO, SETTING, embed, index_root=tmp_path / "product", batch_size=2
    )
    assert result.issue_count == 3
    assert result.unique_texts == 2
    with Session(clean_db) as session:
        assert session.query(EmbeddingIndex).one().issue_count == 3
        assert session.query(IssueEmbedding).count() == 3
