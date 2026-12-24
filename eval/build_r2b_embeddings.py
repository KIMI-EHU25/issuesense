"""Build the four R2b dense indices, one model at a time and resumably."""

from __future__ import annotations

import argparse
import json
import resource
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import (
    build_dense_index,
    dense_index_config,
    index_directory,
    index_key_for_config,
    load_dense_index,
)
from issuesense.embeddings.registry import DENSE_SETTINGS, MODEL_SPECS, ModelSpec
from issuesense.embeddings.runtime import load_runtime
from issuesense.embeddings.texts import all_r2b_texts
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset

INDEX_ROOT = Path("data/embeddings")


def _group_counts(lengths: list[int]) -> dict[str, int]:
    return {
        "short_le_128": sum(value <= 128 for value in lengths),
        "medium_129_512": sum(129 <= value <= 512 for value in lengths),
        "long_513_2048": sum(513 <= value <= 2048 for value in lengths),
        "cut_gt_2048": sum(value > 2048 for value in lengths),
    }


def _token_stats(lengths: np.ndarray) -> dict[str, int | float]:
    return {
        "n": len(lengths),
        "p50": int(np.percentile(lengths, 50)),
        "p90": int(np.percentile(lengths, 90)),
        "p95": int(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
        "share_cut_at_512": round(float((lengths > 512).mean()), 4),
        "share_cut_at_2048": round(float((lengths > 2048).mean()), 4),
    }


def _peak_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("granite", "gte"), required=True)
    parser.add_argument("--index-root", type=Path, default=INDEX_ROOT)
    parser.add_argument("--stats-output", type=Path, required=True)
    parser.add_argument("--batch-512", type=int, default=32)
    parser.add_argument("--batch-2048", type=int, default=8)
    args = parser.parse_args()
    spec: ModelSpec = MODEL_SPECS[args.model]
    engine = make_engine(load_settings().evaluation_database_url)
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    corpora = {slug: load_corpus(engine, slug) for slug in sorted(dataset.repositories)}
    texts = all_r2b_texts(dataset, corpora)
    engine.dispose()
    if len(texts) != 33424:
        raise RuntimeError(f"unexpected text universe size: {len(texts)}")
    print(f"model={args.model} texts={len(texts)} dimensions={spec.dimensions}", flush=True)

    started = time.perf_counter()
    runtime = load_runtime(spec, device="mps")
    load_seconds = runtime.load_seconds
    values = list(texts.values())
    ordered_digests = list(texts)
    lengths = runtime.token_lengths(values)
    lengths_by_digest = {
        digest: int(length) for digest, length in zip(ordered_digests, lengths, strict=True)
    }
    tokenize_seconds = time.perf_counter() - started - load_seconds
    stats: dict[str, object] = {
        "model": args.model,
        "device": "mps",
        "number_type": "float32",
        "text_count": len(texts),
        "documents_historical_or_snapshot": 32954,
        "all_texts": 33424,
        "dimensions": spec.dimensions,
        "load_seconds": round(load_seconds, 2),
        "tokenize_seconds": round(tokenize_seconds, 2),
        "token_lengths_all_texts": _token_stats(lengths),
        "token_groups_all_texts": _group_counts([int(x) for x in lengths]),
        "peak_rss_gb": _peak_rss_gb(),
        "settings": {},
    }

    for setting in [item for item in DENSE_SETTINGS if item.model == args.model]:
        config = dense_index_config(setting, spec)
        key = index_key_for_config(config)
        directory = index_directory(args.index_root, config)
        precomputed = None
        precomputed_digests: set[str] | None = None
        if setting.budget == 2048:
            config512 = dense_index_config(
                next(
                    item
                    for item in DENSE_SETTINGS
                    if item.model == args.model and item.budget == 512
                ),
                spec,
            )
            index512 = load_dense_index(args.index_root, config512)
            precomputed = index512
            precomputed_digests = {
                digest for digest, length in lengths_by_digest.items() if length <= 512
            }
        existing = (directory / "manifest.json").is_file()
        count = {"calls": 0, "texts": 0}
        build_started = time.perf_counter()

        def embed(
            batch: Sequence[str],
            *,
            _count: dict[str, int] = count,
            _budget: int = setting.budget,
        ) -> np.ndarray:
            out = runtime.embed(batch, budget=_budget, batch_size=len(batch))
            _count["calls"] += 1
            _count["texts"] += len(batch)
            if _count["calls"] % 20 == 0:
                print(
                    f"  {args.model} budget={_budget} batches={_count['calls']} "
                    f"texts_embedded={_count['texts']}",
                    flush=True,
                )
            return out

        built = build_dense_index(
            args.index_root,
            config,
            texts,
            embed,
            batch_size=args.batch_512 if setting.budget == 512 else args.batch_2048,
            precomputed=precomputed,
            precomputed_digests=precomputed_digests,
            sort_key=lambda digest: lengths_by_digest[digest],
        )
        build_seconds = time.perf_counter() - build_started
        # An existing manifest is loaded without embedding; count zero is accurate.
        stats["settings"][str(setting.index)] = {
            "index_key": key,
            "budget": setting.budget,
            "already_complete": existing,
            "build_seconds": round(build_seconds, 2),
            "embedding_calls": count["calls"],
            "embedded_texts": count["texts"],
            "vectors": len(built.text_digests),
            "peak_rss_gb": _peak_rss_gb(),
            "storage_bytes": directory.joinpath("vectors.npy").stat().st_size,
            "precomputed_from_512": (
                sum(1 for length in lengths if int(length) <= 512) if setting.budget == 2048 else 0
            ),
        }
        print(
            f"done {args.model} budget={setting.budget} seconds={build_seconds:.1f} "
            f"embedded={count['texts']} vectors={len(built.text_digests)}",
            flush=True,
        )

    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
