"""Measure warm local search and a fresh-process cold start on all title queries."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.final_setting import load_final_setting
from issuesense.evaluation.scoring import query_text
from issuesense.evaluation.search import (
    format_search_hits,
    load_search_index,
    search_loaded,
)


def _timings(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/dev-v1.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/r2a/search-timing.json"))
    parser.add_argument("--cold-runs", type=int, default=5)
    args = parser.parse_args()
    settings = load_settings()
    dataset = load_dataset(args.dataset)
    _, setting = load_final_setting()
    engine = make_engine(settings.database_url)
    warm: dict[str, Any] = {"per_repository": {}}
    cold: dict[str, Any] = {"per_repository": {}}
    all_times: list[float] = []
    for repository in sorted(dataset.repositories):
        corpus = load_corpus(engine, repository)
        queries = [query for query in dataset.queries if query.repository == repository]
        loaded = load_search_index(engine, repository, setting)
        times: list[float] = []
        for query in sorted(queries, key=lambda item: item.number):
            issue = corpus.by_number[query.number]
            text = query_text(issue, "title")
            started = time.perf_counter()
            hits = search_loaded(engine, repository, text, loaded)
            rendered = format_search_hits(hits)
            elapsed = (time.perf_counter() - started) * 1000.0
            if not isinstance(rendered, str):
                raise AssertionError("unexpected render result")
            times.append(elapsed)
        warm["per_repository"][repository] = _timings(times)
        all_times.extend(times)

        cold_times: list[float] = []
        cold_query = query_text(corpus.by_number[queries[0].number], "title")
        for _ in range(args.cold_runs):
            started = time.perf_counter()
            process = subprocess.run(
                [sys.executable, "-m", "issuesense", "search", repository],
                input=cold_query,
                text=True,
                capture_output=True,
                check=False,
            )
            elapsed = (time.perf_counter() - started) * 1000.0
            if process.returncode != 0:
                raise SystemExit(f"cold search failed for {repository}")
            cold_times.append(elapsed)
        cold["per_repository"][repository] = {
            "runs": args.cold_runs,
            "times_ms": cold_times,
            **_timings(cold_times),
        }
    warm["all_title_queries"] = _timings(all_times)
    result = {
        "definitions": {
            "warm": (
                "Index loaded and verified once per repository; per-query time includes "
                "tokenization, bm25s scoring, rounding/ranking, top-10 metadata lookup, "
                "title sanitization and formatting. Excludes index load and fingerprint check."
            ),
            "cold": (
                "A fresh Python process running the CLI search command, including import, "
                "settings, manifest/fingerprint validation, bm25s load, one query and output."
            ),
        },
        "warm": warm,
        "cold_start": cold,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"warm all_title_queries n={warm['all_title_queries']['n']} "
        f"median_ms={warm['all_title_queries']['median_ms']:.3f} "
        f"p95_ms={warm['all_title_queries']['p95_ms']:.3f}"
    )
    for repository in sorted(dataset.repositories):
        print(
            f"warm {repository} n={warm['per_repository'][repository]['n']} "
            f"median_ms={warm['per_repository'][repository]['median_ms']:.3f} "
            f"p95_ms={warm['per_repository'][repository]['p95_ms']:.3f}"
        )
        print(f"cold {repository} median_ms={cold['per_repository'][repository]['median_ms']:.1f}")
    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
