"""Populate only embedding_index and issue_embedding in issuesense_eval."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import DenseIndex, dense_index_config, load_dense_index
from issuesense.embeddings.registry import DENSE_SETTINGS, MODEL_SPECS
from issuesense.embeddings.texts import snapshot_document_text, text_digest
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.search import content_fingerprint_repository
from issuesense.models import EmbeddingIndex, Issue, IssueEmbedding, Repository

INDEX_ROOT = Path("data/embeddings")


def main() -> int:
    started = time.perf_counter()
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    repositories = sorted(dataset.repositories)
    corpora = {repo: load_corpus(engine, repo) for repo in repositories}
    indexes: dict[int, DenseIndex] = {}
    for dense in DENSE_SETTINGS:
        config = dense_index_config(dense, MODEL_SPECS[dense.model])
        indexes[dense.index] = load_dense_index(INDEX_ROOT, config)

    inserted_counts: dict[str, dict[int, int]] = {}
    for repository in repositories:
        with Session(engine) as session:
            owner, name = repository.split("/", 1)
            repo = session.scalar(
                select(Repository).where(Repository.owner == owner, Repository.name == name)
            )
            if repo is None:
                raise RuntimeError(f"repository not found: {repository}")
            number_to_id = {
                int(number): int(issue_id)
                for number, issue_id in session.execute(
                    select(Issue.number, Issue.id).where(Issue.repository_id == repo.id)
                )
            }
            corpus = corpora[repository]
            per_dense: dict[int, int] = {}
            for dense in DENSE_SETTINGS:
                index = indexes[dense.index]
                rows = []
                for issue in corpus.issues:
                    text = snapshot_document_text(issue)
                    if not text:
                        continue
                    digest = text_digest(text)
                    row = index.row_for_text(text)
                    if row is None:
                        raise RuntimeError("a snapshot text has no dense vector")
                    rows.append(
                        {
                            "issue_id": number_to_id[issue.number],
                            "text_digest": digest,
                            "embedding": [float(value) for value in index.vectors[row].tolist()],
                        }
                    )
                existing = session.scalar(
                    select(EmbeddingIndex).where(
                        EmbeddingIndex.repository_id == repo.id,
                        EmbeddingIndex.index_key == index.index_key,
                    )
                )
                if existing is None:
                    embedding_index = EmbeddingIndex(
                        repository_id=repo.id,
                        index_key=index.index_key,
                        config=index.config,
                        dimensions=int(index.config["dimensions"]),
                        content_fingerprint=content_fingerprint_repository(
                            engine, repository
                        ).fingerprint,
                        issue_count=0,
                        status="building",
                    )
                    session.add(embedding_index)
                    session.flush()
                else:
                    embedding_index = existing
                    embedding_index.config = index.config
                    embedding_index.dimensions = int(index.config["dimensions"])
                    embedding_index.content_fingerprint = content_fingerprint_repository(
                        engine, repository
                    ).fingerprint
                    embedding_index.status = "building"
                    embedding_index.issue_count = 0
                session.execute(
                    delete(IssueEmbedding).where(
                        IssueEmbedding.embedding_index_id == embedding_index.id
                    )
                )
                session.execute(
                    IssueEmbedding.__table__.insert(),
                    [
                        {
                            "embedding_index_id": int(embedding_index.id),
                            **row,
                        }
                        for row in rows
                    ],
                )
                embedding_index.issue_count = len(rows)
                embedding_index.status = "ready"
                embedding_index.completed_at = datetime.now(UTC)
                per_dense[dense.index] = len(rows)
            inserted_counts[repository] = per_dense
            session.commit()
    engine.dispose()
    output: dict[str, Any] = {
        "database": "issuesense_eval",
        "inserted_issue_vectors": inserted_counts,
        "counts_by_dense_index": {
            str(dense.index): sum(inserted_counts[repo][dense.index] for repo in repositories)
            for dense in DENSE_SETTINGS
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    Path("runs/r2b/embedding-db.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
