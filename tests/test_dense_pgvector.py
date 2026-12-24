from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import insert, text
from sqlalchemy.engine import Engine

from issuesense.models import EmbeddingIndex, Issue, IssueEmbedding, Repository
from tests.factories import T0


def test_pgvector_cosine_matches_file_scores_and_ordered_candidates(clean_db: Engine) -> None:
    vectors = np.asarray([[1.0, 0.0], [0.6, 0.8], [-1.0, 0.0]], dtype=np.float32)
    query = np.asarray([0.0, 1.0], dtype=np.float32)
    with clean_db.begin() as connection:
        repository_id = connection.execute(
            insert(Repository).values(node_id="R", owner="o", name="r").returning(Repository.id)
        ).scalar_one()
        issue_ids = [
            connection.execute(
                insert(Issue)
                .values(
                    repository_id=repository_id,
                    node_id=f"I{number}",
                    number=number,
                    title="t",
                    state="OPEN",
                    created_at=T0,
                    updated_at=T0,
                    url="u",
                    title_recovery="unchanged",
                    body_recovery="unchanged",
                    content_digest="0" * 64,
                    last_seen_at=T0,
                )
                .returning(Issue.id)
            ).scalar_one()
            for number in (1, 2, 3)
        ]
        index_id = connection.execute(
            insert(EmbeddingIndex)
            .values(
                repository_id=repository_id,
                index_key="k" * 64,
                config={},
                dimensions=2,
                content_fingerprint="f" * 64,
                issue_count=3,
                status="ready",
            )
            .returning(EmbeddingIndex.id)
        ).scalar_one()
        connection.execute(
            insert(IssueEmbedding),
            [
                {
                    "embedding_index_id": index_id,
                    "issue_id": issue_id,
                    "text_digest": f"{number:064d}",
                    "embedding": vector,
                }
                for number, (issue_id, vector) in enumerate(
                    zip(issue_ids, vectors, strict=True), start=1
                )
            ],
        )
        rows: Any = connection.execute(
            text(
                "SELECT i.number, 1.0 - (e.embedding <=> CAST(:q AS vector)) "
                "FROM issue_embedding e JOIN issue i ON i.id = e.issue_id "
                "WHERE e.embedding_index_id = :index_id "
                "ORDER BY e.embedding <=> CAST(:q AS vector), i.number"
            ),
            {"q": "[0,1]", "index_id": index_id},
        ).all()
    ordered = [int(number) for number, _ in rows]
    scores = np.asarray([float(score) for _, score in rows])
    expected = vectors.astype(float) @ query.astype(float)
    assert ordered == [2, 1, 3]
    assert np.allclose(scores, expected[[1, 0, 2]], atol=0.000001)
