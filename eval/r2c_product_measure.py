"""R2c product measurement: cold DenseRetriever load and loaded search latency."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.texts import creation_query_text
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.retrieval.dense import DenseRetriever


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, default=None)
    args = parser.parse_args()
    settings = load_settings()
    # Query texts come from the frozen dev-v1 evaluation DB (not from the
    # product DB), so these measurements use the same 439 title queries.
    evaluation_engine = make_engine(settings.evaluation_database_url)
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    corpus = load_corpus(evaluation_engine, args.repository)
    queries = [
        creation_query_text(corpus.by_number[query.number], "title")
        for query in sorted(
            (item for item in dataset.queries if item.repository == args.repository),
            key=lambda item: item.number,
        )
    ]
    evaluation_engine.dispose()

    product_engine = make_engine(settings.database_url)
    retriever = DenseRetriever(
        product_engine,
        DENSE_SETTINGS[1],
        index_root=args.index_root,
        device=args.device,
    )
    started = time.perf_counter()
    first = retriever.readiness(args.repository)
    ready = retriever.wait_until_ready(args.repository, timeout=120)
    load_seconds = time.perf_counter() - started
    if ready.status.value != "ready":
        raise RuntimeError(f"retriever did not become ready: {ready.status.value}")
    assert retriever._runtime is not None
    runtime = retriever._runtime
    # The wait helper polls readiness; time from the first status call until
    # the background worker publishes ready.  Exclude one warm-up query.
    if queries:
        retriever.search(args.repository, queries[0], limit=10)
    times: list[float] = []
    for query_text in queries:
        t = time.perf_counter()
        result = retriever.search(args.repository, query_text, limit=10)
        times.append((time.perf_counter() - t) * 1000.0)
        if not result.items:
            raise RuntimeError("loaded search returned no results")
    product_engine.dispose()
    try:
        import torch

        mps_driver = (
            float(torch.mps.driver_allocated_memory() / 1e9) if runtime.device == "mps" else None
        )
    except Exception:
        mps_driver = None
    import numpy as np

    array = np.asarray(times)
    output = {
        "repository": args.repository,
        "device": runtime.device,
        "query_count": len(queries),
        "first_readiness_status": first.status.value,
        "final_readiness_status": ready.status.value,
        "load_seconds": load_seconds,
        "load_poll_included": True,
        "warmup_excluded": True,
        "search_ms": {
            "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)),
            "max": float(np.max(array)),
            "mean": float(np.mean(array)),
        },
        "memory": {
            "process_peak_rss_gb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3
            ),
            "mps_driver_gb": mps_driver,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
