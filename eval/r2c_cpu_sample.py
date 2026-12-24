"""P4 CPU build estimate from a deterministic 500-text sample."""

from __future__ import annotations

import argparse
import json
import random
import resource
import time
from pathlib import Path
from typing import Any

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.product import current_snapshot_texts
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.runtime import load_runtime


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-per-repository", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings()
    engine = make_engine(settings.database_url)
    repo_names = sorted(settings.allowed_repositories)
    snapshots = {repo: current_snapshot_texts(engine, repo) for repo in repo_names}
    engine.dispose()
    spec = DENSE_SETTINGS[1].model_spec
    started = time.perf_counter()
    runtime = load_runtime(spec, device="cpu")
    load_wall = time.perf_counter() - started
    outputs: dict[str, Any] = {}
    for position, repo in enumerate(repo_names):
        unique = {item.digest: item.text for item in snapshots[repo]}
        rng = random.Random(args.seed + position)
        keys = rng.sample(sorted(unique), k=min(args.sample_per_repository, len(unique)))
        sample = [unique[key] for key in keys]
        lengths = runtime.token_lengths(sample)
        ordered = [
            text
            for _length, text in sorted(
                zip(lengths, sample, strict=True), key=lambda item: (int(item[0]), item[1])
            )
        ]
        sample_started = time.perf_counter()
        for start in range(0, len(ordered), args.batch_size):
            batch = ordered[start : start + args.batch_size]
            runtime.embed(batch, budget=DENSE_SETTINGS[1].budget, batch_size=len(batch))
        sample_seconds = time.perf_counter() - sample_started
        outputs[repo] = {
            "total_unique_texts": len(unique),
            "sample_texts": len(sample),
            "sample_seconds": sample_seconds,
            "sample_ms_per_text": sample_seconds * 1000.0 / len(sample),
            "estimated_embedding_seconds": sample_seconds * len(unique) / len(sample),
            "estimated_embedding_minutes": sample_seconds * len(unique) / len(sample) / 60.0,
        }
    result = {
        "device": "cpu",
        "model": spec.key,
        "budget": DENSE_SETTINGS[1].budget,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "sample_per_repository_requested": args.sample_per_repository,
        "total_sample_texts": sum(item["sample_texts"] for item in outputs.values()),
        "sample_sorted_by_token_length": True,
        "calculation": (
            "sample_seconds * unique_text_count / sample_text_count; "
            "embedding pass only; excluding model load, tokenization and DB writes"
        ),
        "load_wall_seconds": load_wall,
        "load_reported_seconds": runtime.load_seconds,
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3),
        "repositories": outputs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
