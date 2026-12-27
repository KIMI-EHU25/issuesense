"""R6 CPU speed: all eligible title queries to ten results; a separate output file.

Two steps, because the protocol wants Linux without a GPU and the freeze check
needs Git and the exact library versions of the evaluation:

* ``--step prepare`` on the evaluation computer: the full freeze check, the
  keyword index, the rows for the product retriever, and an identity file with
  the hashes of all inputs.
* ``--step measure`` in a Linux container: the same input hashes, then only the
  times. The versions that really ran are written into the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from r6_db import require_r6_database
from r6_freeze import current_environment, guard_for_scoring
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
from issuesense.evaluation.search import LoadedSearchIndex, build_search_index, load_search_index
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


def _peak_rss_gb() -> float:
    """Peak memory of this process; Linux counts in KiB, macOS in bytes."""

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak * (1 if sys.platform == "darwin" else 1024) / 1e9, 2)


def _identity(args: argparse.Namespace) -> dict[str, str | None]:
    """Hashes of everything the measured numbers depend on."""

    files = {
        "dataset_sha256": args.dataset,
        "results_sha256": args.results,
        "protocol_freeze_sha256": args.protocol_freeze,
        "dataset_freeze_sha256": args.dataset_freeze,
        "speed_tool_sha256": Path(__file__),
    }
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest() if path is not None else None
        for name, path in files.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/r6/dataset.json"))
    parser.add_argument("--results", type=Path, default=Path("runs/r6/results.json"))
    parser.add_argument("--index-root", type=Path, default=Path("runs/r6/dense"))
    parser.add_argument("--bm25-index-root", type=Path, default=Path("indexes/r2a"))
    parser.add_argument("--protocol-freeze", type=Path)
    parser.add_argument("--dataset-freeze", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/r6/speed.json"))
    parser.add_argument("--step", choices=("all", "prepare", "measure"), default="all")
    parser.add_argument("--identity", type=Path, default=Path("runs/r6/speed-identity.json"))
    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)
    require_r6_database(sorted(dataset.repositories))
    identity = _identity(args)
    if args.step == "measure":
        if not args.identity.is_file():
            raise ValueError("speed step: run --step prepare on the evaluation computer first")
        if json.loads(args.identity.read_text()) != identity:
            raise ValueError("speed step: an input changed since --step prepare")
    else:
        guard_for_scoring(args.dataset, args.protocol_freeze, args.dataset_freeze)
    result = json.loads(args.results.read_text())
    if result.get("dataset_sha256") != identity["dataset_sha256"]:
        raise ValueError("speed step refuses a results/dataset mismatch")
    confirmations = {
        str(item.get("old")): str(item.get("new"))
        for item in dataset.reference_confirmations
        if item.get("outcome") == "address" and item.get("new")
    }
    started = time.perf_counter()
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    repositories = sorted(dataset.repositories)
    corpora = {
        repo: load_corpus(engine, repo, history_rule="r6", reference_confirmations=confirmations)
        for repo in repositories
    }
    final_dense = int(result["config"]["dense_1"]["dense_setting_index"])
    final_hybrid = result["config"]["hybrid_13"]
    hybrid_dense = int(final_hybrid["dense_setting_index"])
    final_bm25_index = int(result["config"]["bm25_60"]["bm25_setting_index"])
    if (final_dense, final_bm25_index, hybrid_dense) != (1, 60, 3):
        raise ValueError("speed step requires dense 1, BM25 60 and hybrid 13")
    if len([q for q in dataset.queries if q.eligible_forms]) == 0:
        raise ValueError("speed step has no title queries")
    bm25_all = all_settings(("A", "B2"))

    bm25_load: dict[str, float] = {}
    bm25_loaded: dict[str, LoadedSearchIndex] = {}
    node_ids: dict[str, dict[int, str]] = {}
    for repo in repositories:
        t = time.perf_counter()
        try:
            bm25_loaded[repo] = load_search_index(
                engine, repo, bm25_all[final_bm25_index], index_root=args.bm25_index_root
            )
        except Exception:
            if args.step == "measure":
                raise
            build_search_index(
                engine, repo, bm25_all[final_bm25_index], index_root=args.bm25_index_root
            )
            bm25_loaded[repo] = load_search_index(
                engine, repo, bm25_all[final_bm25_index], index_root=args.bm25_index_root
            )
        bm25_load[repo] = time.perf_counter() - t
        node_ids[repo] = _node_ids(engine, repo)
    adapters = {repo: _BM25Adapter(bm25_loaded[repo], node_ids[repo]) for repo in repositories}
    from datetime import UTC, datetime

    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from issuesense.embeddings.index import dense_index_config, index_key_for_config
    from issuesense.embeddings.product import current_snapshot_texts
    from issuesense.evaluation.fingerprint import fingerprint_repository
    from issuesense.evaluation.search import content_fingerprint_repository
    from issuesense.models import EmbeddingIndex, Repository

    before = {repo: fingerprint_repository(engine, repo).fingerprint for repo in repositories}
    for repo in repositories if args.step != "measure" else ():
        owner, _, name = repo.partition("/")
        with Session(engine) as session:
            repository_row = session.scalar(
                select(Repository).where(Repository.owner == owner, Repository.name == name)
            )
            if repository_row is None:
                raise ValueError(f"repository not stored: {repo}")
            for setting_index in (final_dense, hybrid_dense):
                setting = DENSE_SETTINGS[setting_index]
                config = dense_index_config(setting, setting.model_spec)
                key = index_key_for_config(config)
                row = session.scalar(
                    select(EmbeddingIndex).where(
                        EmbeddingIndex.repository_id == repository_row.id,
                        EmbeddingIndex.index_key == key,
                    )
                )
                values = {
                    "config": dict(config),
                    "dimensions": int(config["dimensions"]),
                    "content_fingerprint": content_fingerprint_repository(engine, repo).fingerprint,
                    "issue_count": len(current_snapshot_texts(engine, repo)),
                }
                if row is None:
                    row = EmbeddingIndex(
                        repository_id=int(repository_row.id),
                        index_key=key,
                        status="ready",
                        completed_at=datetime.now(UTC),
                        **values,
                    )
                    session.add(row)
                else:
                    for field, value in values.items():
                        setattr(row, field, value)
                    row.status = "ready"
                session.flush()
            session.commit()
    after = {repo: fingerprint_repository(engine, repo).fingerprint for repo in repositories}
    if before != after:
        raise RuntimeError("speed row preparation changed a dataset fingerprint")
    if args.step == "prepare":
        engine.dispose()
        args.identity.parent.mkdir(parents=True, exist_ok=True)
        args.identity.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
        print(f"prepared; now run --step measure on Linux without a GPU ({args.identity})")
        return 0
    cache: dict[int, DenseRetriever] = {}
    dense_load: dict[int, dict[str, float]] = {}
    for index in sorted({final_dense, hybrid_dense}):
        t = time.perf_counter()
        retriever = DenseRetriever(
            engine,
            DENSE_SETTINGS[index],
            index_root=args.index_root,
            device="cpu",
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
            retrievers: tuple[tuple[str, Any], ...] = (
                ("bm25", adapters[repo]),
                ("dense", cache[final_dense]),
                ("hybrid", hybrids[repo]),
            )
            for name, retriever in retrievers:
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
        mps_memory = None
    except Exception:
        mps_memory = None
    if sum(len(value) for value in queries.values()) != int(
        result["counts"]["query_forms"]["title"]
    ):
        raise ValueError("speed query count differs from results title query count")
    output = {
        "fingerprint_unchanged_after_speed_rows": before == after,
        "fingerprints_before": before,
        "fingerprints_after": after,
        "identity": identity,
        "environment": current_environment(),
        "device": "cpu",
        "cpu_description": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": __import__("os").cpu_count(),
        },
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
            "process_peak_rss_gb": _peak_rss_gb(),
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
    from issuesense.safe_output import run_safely

    raise SystemExit(run_safely(main))
