"""Build both frozen R6 dense settings from an empty index root.

This is the full-run command.  ``r6_embed_new_texts.py`` is only for adding
new digests to already finished R2b rehearsal indices; it cannot start from
nothing.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from r6_db import require_r6_database
from r6_freeze import guard_for_dataset

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import (
    build_dense_index,
    dense_index_config,
    index_key_for_config,
)
from issuesense.embeddings.registry import DENSE_SETTINGS, DenseSetting
from issuesense.embeddings.runtime import ModelRuntime, load_runtime
from issuesense.embeddings.texts import all_r2b_texts
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/r6/dataset.json"))
    parser.add_argument("--index-root", type=Path, default=Path("runs/r6/dense"))
    parser.add_argument("--protocol-freeze", type=Path)
    parser.add_argument("--repositories", nargs="+")
    parser.add_argument("--limit-issues", type=int, help="small rehearsal probe only")
    parser.add_argument("--stats-output", type=Path)
    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)
    repositories = list(args.repositories or sorted(dataset.repositories))
    guard_for_dataset(repositories, args.protocol_freeze)
    require_r6_database(repositories)
    confirmations = {
        str(item.get("old")): str(item.get("new"))
        for item in dataset.reference_confirmations
        if item.get("outcome") == "address" and item.get("new")
    }
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    try:
        corpora = {
            slug: load_corpus(
                engine, slug, history_rule="r6", reference_confirmations=confirmations
            )
            for slug in repositories
        }
    finally:
        engine.dispose()
    if args.repositories:
        dataset = replace(
            dataset,
            repositories={
                slug: repo for slug, repo in dataset.repositories.items() if slug in corpora
            },
        )
    if args.limit_issues is not None:
        if args.limit_issues < 1:
            raise ValueError("--limit-issues must be positive")
        limited = {}
        for slug, corpus in corpora.items():
            keep = {issue.number for issue in corpus.issues[: args.limit_issues]}
            limited[slug] = replace(
                corpus, issues=tuple(issue for issue in corpus.issues if issue.number in keep)
            )
        corpora = limited
        dataset = replace(
            dataset,
            queries=tuple(
                query
                for query in dataset.queries
                if query.repository in corpora
                and query.number in {i.number for i in corpora[query.repository].issues}
            ),
        )
    else:
        dataset = replace(
            dataset,
            queries=tuple(q for q in dataset.queries if q.repository in corpora),
        )
    texts = all_r2b_texts(dataset, corpora)
    if not texts:
        raise ValueError("the selected repositories and issues contain no dense texts")
    print(f"texts={len(texts)} repositories={','.join(sorted(corpora))}", flush=True)
    stats: dict[str, object] = {
        "text_count": len(texts),
        "repositories": sorted(corpora),
        "limit_issues": args.limit_issues,
        "settings": {},
    }
    runtime_cache: dict[str, ModelRuntime] = {}
    for setting in DENSE_SETTINGS:
        if setting.index not in (1, 3):
            continue
        config = dense_index_config(setting, setting.model_spec)
        cached_runtime = runtime_cache.get(setting.model_spec.key)
        if cached_runtime is None:
            active_runtime = load_runtime(setting.model_spec)
            runtime_cache[setting.model_spec.key] = active_runtime
        else:
            active_runtime = cached_runtime
        lengths = active_runtime.token_lengths(list(texts.values()))
        by_digest = dict(zip(texts, (int(x) for x in lengths), strict=True))
        started = time.perf_counter()

        def embed(
            batch: Sequence[str],
            _setting: DenseSetting = setting,
            _runtime: ModelRuntime = active_runtime,
        ) -> np.ndarray:
            return np.asarray(
                _runtime.embed(batch, budget=_setting.budget, batch_size=len(batch)),
                dtype=np.float32,
            )

        built = build_dense_index(
            args.index_root,
            config,
            texts,
            embed,
            batch_size=8,
            sort_key=by_digest.__getitem__,
        )
        elapsed = round(time.perf_counter() - started, 2)
        stats["settings"][str(setting.index)] = {  # type: ignore[index]
            "index_key": index_key_for_config(config),
            "vectors": len(built.text_digests),
            "seconds": elapsed,
        }
        print(
            f"index {setting.index} built: {len(built.text_digests)} vectors in {elapsed}s",
            flush=True,
        )
    if args.stats_output is not None:
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        args.stats_output.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    from issuesense.safe_output import run_safely

    raise SystemExit(run_safely(main))
