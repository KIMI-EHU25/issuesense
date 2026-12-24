"""P5: compare DenseRetriever on the product DB copy to R2b Snapshot top-10s."""

from __future__ import annotations

import json
from pathlib import Path

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.texts import creation_query_text
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.r2b import candidate_dense_documents
from issuesense.retrieval.dense import DenseRetriever


def main() -> int:
    settings = load_settings()
    # The expected Snapshot outcomes and query definitions come from dev-v1.
    expected: dict[tuple[str, int], tuple[int, ...]] = {}
    with Path("runs/r2c/rrf-rounded/per-query.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row["system"] == "dense"
                and row["setting_index"] == 1
                and row["mode"] == "snapshot"
                and row["query_form"] == "title"
            ):
                expected[(row["repository"], row["issue_number"])] = tuple(row["top10"])

    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    evaluation_engine = make_engine(settings.evaluation_database_url)
    corpora = {
        repository: load_corpus(evaluation_engine, repository)
        for repository in sorted(dataset.repositories)
    }
    documents = candidate_dense_documents(corpora, dataset)
    evaluation_engine.dispose()
    product_engine = make_engine(settings.database_url)
    retriever = DenseRetriever(product_engine, DENSE_SETTINGS[1], device="mps")
    readiness = retriever.wait_until_ready("astral-sh/uv", timeout=120)
    if readiness.status.value != "ready":
        raise RuntimeError(f"uv retriever not ready: {readiness.status.value}")
    readiness = retriever.wait_until_ready("astral-sh/ruff", timeout=120)
    if readiness.status.value != "ready":
        raise RuntimeError(f"ruff retriever not ready: {readiness.status.value}")

    matched = 0
    mismatches = []
    max_limit = 0
    for query in sorted(dataset.queries, key=lambda item: (item.repository, item.number)):
        key = (query.repository, query.number)
        corpus = corpora[query.repository]
        text = creation_query_text(corpus.by_number[query.number], "title")
        allowed = set(documents[(query.repository, query.number, "snapshot")].numbers.tolist())
        target = expected[key]
        limit = 50
        picked: list[int] = []
        while True:
            result = retriever.search(query.repository, text, limit=limit)
            picked = [item.issue.number for item in result.items if item.issue.number in allowed]
            max_limit = max(max_limit, limit)
            if len(picked) >= 10 or len(result.items) < limit:
                break
            limit = min(limit * 4, 10000)
        got = tuple(picked[:10])
        if got == target:
            matched += 1
        else:
            mismatches.append(
                {
                    "repository": query.repository,
                    "issue_number": query.number,
                    "expected": target,
                    "got": got,
                    "limit_used": limit,
                }
            )
    product_engine.dispose()
    output = {
        "matched": matched,
        "queries": len(dataset.queries),
        "mismatches": mismatches,
        "passed": not mismatches and matched == len(dataset.queries),
        "database": "issuesense_a_product",
        "settings_index": 1,
        "device": "mps",
        "time_filter": "issue.created_at < query_issue.created_at",
        "query_text": "creation title",
        "max_limit_queried": max_limit,
    }
    Path("runs/r2c/p5-product-check.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
