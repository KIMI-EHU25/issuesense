"""D10 final-system speed: query text to ten RetrievalResult items, all 439 titles."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from issuesense.config import load_settings
from issuesense.contracts import (
    IndexReadiness,
    IndexStatus,
    IssueRef,
    RankedIssue,
    RetrievalResult,
    RetrieverName,
)
from issuesense.db import make_engine
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.texts import state_text
from issuesense.evaluation.bm25 import all_settings
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.final_setting import load_final_setting
from issuesense.evaluation.search import LoadedSearchIndex, load_search_index
from issuesense.models import Issue, Repository
from issuesense.retrieval.dense import DenseRetriever
from issuesense.retrieval.hybrid import HybridRetriever


class _BM25Adapter:
    def __init__(self, loaded: LoadedSearchIndex, node_ids: dict[int, str]) -> None:
        self.loaded = loaded
        self.node_ids = node_ids

    @property
    def name(self) -> RetrieverName:
        return RetrieverName.BM25

    def readiness(self, repository: str) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.BM25,
            status=IndexStatus.READY,
            index_id=self.loaded.setting.config_hash,
            issue_count=len(self.loaded.numbers),
        )

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        numbers = self.loaded.search_numbers(query, limit=limit)
        return RetrievalResult(
            index_id=self.loaded.setting.config_hash,
            items=tuple(
                RankedIssue(
                    issue=IssueRef(
                        node_id=self.node_ids[number], repository=repository, number=number
                    ),
                    rank=rank,
                    retriever=RetrieverName.BM25,
                )
                for rank, (number, _score) in enumerate(numbers, start=1)
            ),
        )


def _pct(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "n": len(array),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
    }


def _node_ids(engine: Any, repository: str) -> dict[int, str]:
    with Session(engine) as session:
        owner, name = repository.split("/", 1)
        return {
            int(number): str(node_id)
            for number, node_id in session.execute(
                select(Issue.number, Issue.node_id)
                .join(Repository, Repository.id == Issue.repository_id)
                .where(Repository.owner == owner, Repository.name == name)
            )
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    repositories = sorted(dataset.repositories)
    corpora = {repo: load_corpus(engine, repo) for repo in repositories}
    result = json.loads(Path("runs/r2b/results.json").read_text())
    final_dense = int(result["final_dense_setting_index"])
    final_hybrid = result["final_hybrid"]
    hybrid_dense = int(final_hybrid["dense_index"])
    final_bm25_index, _selected_bm25 = load_final_setting()
    if final_bm25_index != 60:
        raise RuntimeError("R2b final BM25 is expected to be setting 60")
    bm25_all = all_settings(("A", "B2"))

    bm25_load: dict[str, float] = {}
    bm25_loaded: dict[str, LoadedSearchIndex] = {}
    node_ids: dict[str, dict[int, str]] = {}
    for repo in repositories:
        t = time.perf_counter()
        bm25_loaded[repo] = load_search_index(
            engine, repo, bm25_all[final_bm25_index], index_root=Path("indexes/r2a")
        )
        bm25_load[repo] = time.perf_counter() - t
        node_ids[repo] = _node_ids(engine, repo)
    adapters = {repo: _BM25Adapter(bm25_loaded[repo], node_ids[repo]) for repo in repositories}
    cache: dict[int, DenseRetriever] = {}
    dense_load: dict[int, dict[str, float]] = {}
    for index in sorted({final_dense, hybrid_dense}):
        t = time.perf_counter()
        retriever = DenseRetriever(
            engine,
            DENSE_SETTINGS[index],
            index_root=Path("data/embeddings"),
            device=args.device,
        )
        for repo in repositories:
            retriever.wait_until_ready(repo)  # pre-load index, runtime and projections
        dense_load[index] = {"total_seconds": time.perf_counter() - t}
        cache[index] = retriever
    # Build per-repository adapters for the hybrid too (the readiness/search
    # pass needs exactly the repository of each query).
    hybrids = {
        repo: HybridRetriever(
            cache[hybrid_dense],
            adapters[repo],
            k=int(final_hybrid["k"]),
            depth=int(final_hybrid["depth"]),
        )
        for repo in repositories
    }
    queries: dict[str, list[tuple[int, str]]] = {repo: [] for repo in repositories}
    for query in sorted(dataset.queries, key=lambda item: (item.repository, item.number)):
        issue = corpora[query.repository].by_number[query.number]
        state = issue.creation_state("title")
        raw = state_text(state)
        queries[query.repository].append((query.number, raw))

    # A small warm-up is not part of the 439 timed calls; all models/indexes
    # are already loaded and readiness cached before warm-up.
    for repo in repositories:
        cache[final_dense].search(repo, "warm up", limit=1)
        adapters[repo].search(repo, "warm up", limit=1)
        hybrids[repo].search(repo, "warm up", limit=1)

    timings: dict[str, dict[str, list[float]]] = {
        "bm25": {repo: [] for repo in repositories},
        "dense": {repo: [] for repo in repositories},
        "hybrid": {repo: [] for repo in repositories},
    }
    for repo in repositories:
        for _number, raw in queries[repo]:
            for name, retriever in (
                ("bm25", adapters[repo]),
                ("dense", cache[final_dense]),
                ("hybrid", hybrids[repo]),
            ):
                started_at = time.perf_counter()
                retriever.search(repo, raw, limit=10)
                timings[name][repo].append((time.perf_counter() - started_at) * 1000.0)

    per_system: dict[str, Any] = {}
    for name in ("bm25", "dense", "hybrid"):
        all_times = [value for repo in repositories for value in timings[name][repo]]
        per_system[name] = {
            "all_title_queries": _pct(all_times),
            "per_repository": {repo: _pct(timings[name][repo]) for repo in repositories},
        }
    try:
        import torch

        mps_memory = (
            float(torch.mps.driver_allocated_memory() / 1e9) if args.device == "mps" else None
        )
    except Exception:
        mps_memory = None
    output = {
        "device": args.device,
        "query_count": sum(len(value) for value in queries.values()),
        "timed_query_count": sum(len(value) for value in timings["bm25"].values()),
        "warmup_excluded": True,
        "definition": (
            "Raw creation-title query text to a ten-item RetrievalResult with models and "
            "indexes loaded. Includes cleaning/tokenization, query embedding when dense, "
            "scoring/ranking and RRF; excludes model/index loading and evidence lookup."
        ),
        "systems": per_system,
        "load_seconds": {
            "bm25_per_repository": bm25_load,
            "dense_index_and_runtime": {str(key): value for key, value in dense_load.items()},
        },
        "memory": {
            "process_peak_rss_gb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2
            ),
            "mps_driver_gb": mps_memory,
        },
        "total_script_seconds": time.perf_counter() - started,
        "final_dense_index": final_dense,
        "final_hybrid": final_hybrid,
        "bm25_setting_index": final_bm25_index,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output["systems"], indent=2, sort_keys=True))
    print("load", json.dumps(output["load_seconds"]))
    print("memory", json.dumps(output["memory"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
