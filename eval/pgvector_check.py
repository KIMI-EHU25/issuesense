"""Exact pgvector Snapshot check against file-based dense ranking."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import DenseIndex, dense_index_config, load_dense_index
from issuesense.embeddings.registry import DENSE_SETTINGS, MODEL_SPECS
from issuesense.embeddings.texts import creation_query_text
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.r2b import candidate_dense_documents

INDEX_ROOT = Path("data/embeddings")


def _file_scores(
    index: DenseIndex, query_text: str, docs: Sequence[str | None], numbers: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    qrow = index.row_for_text(query_text)
    if qrow is None:
        raise RuntimeError("query text has no dense vector")
    rows = {digest: row for row, digest in enumerate(index.text_digests)}
    valid = [
        (int(number), rows[digest])
        for number, digest in zip(numbers, docs, strict=True)
        if digest is not None
    ]
    if not valid:
        return np.empty(0), np.empty(0), []
    nums = np.asarray([item[0] for item in valid], dtype=np.int64)
    vectors = index.vectors[[item[1] for item in valid]].astype(np.float64)
    scores = vectors @ index.vectors[qrow].astype(np.float64)
    return nums, scores, [int(number) for number in nums]


def _pg_top(
    connection: object,
    *,
    index_id: int,
    repository_id: int,
    cutoff: object,
    vector_literal: str,
    limit: int,
) -> list[tuple[int, float]]:
    rows = connection.execute(
        text(
            "SELECT i.number, "
            "1.0 - (ie.embedding <=> CAST(:q AS vector)) AS similarity "
            "FROM issue_embedding ie JOIN issue i ON i.id = ie.issue_id "
            "WHERE ie.embedding_index_id = :index_id "
            "AND i.repository_id = :repository_id "
            "AND i.created_at < :cutoff "
            "ORDER BY ie.embedding <=> CAST(:q AS vector), i.number "
            "LIMIT :limit"
        ),
        {
            "q": vector_literal,
            "index_id": index_id,
            "repository_id": repository_id,
            "cutoff": cutoff,
            "limit": limit,
        },
    ).all()
    return [(int(number), float(similarity)) for number, similarity in rows]


def main() -> int:
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    engine = make_engine(load_settings().evaluation_database_url)
    corpora = {repo: load_corpus(engine, repo) for repo in sorted(dataset.repositories)}
    documents = candidate_dense_documents(corpora, dataset)
    indexes = {
        setting.index: load_dense_index(
            INDEX_ROOT, dense_index_config(setting, MODEL_SPECS[setting.model])
        )
        for setting in DENSE_SETTINGS
    }
    totals = {"queries": 0, "order_differences_within_tolerance": 0}
    max_abs_similarity = 0.0
    near_cases: list[dict[str, object]] = []
    violations: list[dict[str, object]] = []
    with Session(engine) as session:
        repo_ids = {
            repo: int(
                session.scalar(
                    # A literal slug split is safe: repository slugs are validated
                    # by the frozen dataset and the contract.
                    text("SELECT id FROM repository WHERE owner = :owner AND name = :name"),
                    {"owner": repo.split("/", 1)[0], "name": repo.split("/", 1)[1]},
                )
            )
            for repo in sorted(dataset.repositories)
        }
        for setting in DENSE_SETTINGS:
            index = indexes[setting.index]
            for repo in sorted(dataset.repositories):
                index_id = int(
                    session.scalar(
                        text(
                            "SELECT id FROM embedding_index WHERE repository_id = :repo_id "
                            "AND index_key = :key"
                        ),
                        {"repo_id": repo_ids[repo], "key": index.index_key},
                    )
                )
                for query in sorted(
                    (q for q in dataset.queries if q.repository == repo),
                    key=lambda q: q.number,
                ):
                    issue = corpora[repo].by_number[query.number]
                    docs = documents[(repo, query.number, "snapshot")]
                    for form in ("title", "title_body"):
                        if form not in query.eligible_forms:
                            continue
                        qtext = creation_query_text(issue, form)
                        qrow = index.row_for_text(qtext)
                        if qrow is None:
                            continue
                        vector_literal = (
                            "["
                            + ",".join(repr(float(value)) for value in index.vectors[qrow])
                            + "]"
                        )
                        file_numbers, file_scores, _ = _file_scores(
                            index,
                            qtext,
                            docs.digests,
                            docs.numbers.tolist(),
                        )
                        if not len(file_numbers):
                            continue
                        file_order = np.lexsort((file_numbers, -np.round(file_scores, 6)))[:101]
                        file_top = [int(file_numbers[i]) for i in file_order[:100]]
                        file_rank = {
                            int(file_numbers[i]): rank for rank, i in enumerate(file_order, start=1)
                        }
                        file_rank_full = {
                            int(file_numbers[i]): rank
                            for rank, i in enumerate(
                                np.lexsort((file_numbers, -np.round(file_scores, 6)))
                            )
                        }
                        file_score_by_number = {
                            int(number): float(score)
                            for number, score in zip(file_numbers, file_scores, strict=True)
                        }
                        pg_rows = _pg_top(
                            session,
                            index_id=index_id,
                            repository_id=repo_ids[repo],
                            cutoff=issue.created_at,
                            vector_literal=vector_literal,
                            limit=101,
                        )
                        pg_top = [number for number, _ in pg_rows[:100]]
                        if not pg_rows:
                            violations.append(
                                {
                                    "setting": setting.index,
                                    "repository": repo,
                                    "number": query.number,
                                    "form": form,
                                    "reason": "pgvector returned no rows",
                                }
                            )
                            continue
                        for number, similarity in pg_rows:
                            if number in file_rank:
                                candidate_index = int(np.flatnonzero(file_numbers == number)[0])
                                diff = abs(float(file_scores[candidate_index]) - similarity)
                                max_abs_similarity = max(max_abs_similarity, diff)
                                if diff > 0.000001:
                                    violations.append(
                                        {
                                            "setting": setting.index,
                                            "repository": repo,
                                            "number": query.number,
                                            "form": form,
                                            "issue": number,
                                            "file_score": float(file_scores[candidate_index]),
                                            "pg_similarity": similarity,
                                            "abs_diff": diff,
                                        }
                                    )
                        totals["queries"] += 1
                        if pg_top != file_top:
                            # Every order difference (including a top-100 boundary
                            # swap) must be between a pair whose file scores differ
                            # by <0.000002.
                            pairs = []
                            positions_pg = {number: i for i, number in enumerate(pg_top)}
                            union = sorted(
                                set(file_top) | set(pg_top), key=file_rank_full.__getitem__
                            )
                            for i, a in enumerate(union):
                                for b in union[i + 1 :]:
                                    if positions_pg.get(a, 10**6) > positions_pg.get(b, 10**6):
                                        gap = abs(file_score_by_number[a] - file_score_by_number[b])
                                        pairs.append({"a": a, "b": b, "file_gap": gap})
                            if pairs and max(float(pair["file_gap"]) for pair in pairs) < 0.000002:
                                totals["order_differences_within_tolerance"] += 1
                                near_cases.append(
                                    {
                                        "setting": setting.index,
                                        "repository": repo,
                                        "number": query.number,
                                        "form": form,
                                        "same_top100_set": set(pg_top) == set(file_top),
                                        "pairs": pairs[:10],
                                    }
                                )
                            elif pairs:
                                violations.append(
                                    {
                                        "setting": setting.index,
                                        "repository": repo,
                                        "number": query.number,
                                        "form": form,
                                        "reason": "order differs beyond the near-tie tolerance",
                                        "max_file_gap": max(
                                            float(pair["file_gap"]) for pair in pairs
                                        ),
                                    }
                                )
                            else:
                                violations.append(
                                    {
                                        "setting": setting.index,
                                        "repository": repo,
                                        "number": query.number,
                                        "form": form,
                                        "reason": "top-10/100 sets differ",
                                    }
                                )
    engine.dispose()
    result = {
        "queries_compared": totals["queries"],
        "max_abs_similarity_difference": max_abs_similarity,
        "score_tolerance": 0.000001,
        "same_scored_order_except": "file-score gap < 0.000002",
        "order_differences_within_tolerance": totals["order_differences_within_tolerance"],
        "near_tie_order_cases": near_cases,
        "violations": violations,
        "passed": (not violations and max_abs_similarity <= 0.000001 and totals["queries"] > 0),
        "coverage_guard": "queries_compared > 0",
    }
    Path("runs/r2b/pgvector-check.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True)[:10000])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
