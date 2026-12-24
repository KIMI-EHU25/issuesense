"""R2b long-error check with the final BM25, dense and hybrid systems."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import DenseIndex, dense_index_config, load_dense_index
from issuesense.embeddings.registry import DENSE_SETTINGS, MODEL_SPECS
from issuesense.embeddings.texts import text_digest
from issuesense.evaluation.bm25 import SnapshotIndex, all_settings, rank_scores
from issuesense.evaluation.corpus import RepositoryCorpus, load_corpus
from issuesense.evaluation.dataset import EvaluationDataset, load_dataset
from issuesense.evaluation.long_error import LongErrorQuery, select_long_error_queries
from issuesense.evaluation.metrics import QueryOutcome, aggregate_metrics
from issuesense.evaluation.r2b import candidate_dense_documents, rrf_fuse
from issuesense.evaluation.replay import ReplayState
from issuesense.evaluation.tokenizer import cached_tokens

INDEX_ROOT = Path("data/embeddings")


def _outcome(
    query: LongErrorQuery, ranked: list[int] | tuple[int, ...], config_hash: str
) -> QueryOutcome:
    correct = set(query.earlier_cluster_members)
    first = next((rank for rank, number in enumerate(ranked, start=1) if number in correct), None)
    direct = ranked.index(query.direct_target) + 1 if query.direct_target in ranked else None
    return QueryOutcome(
        repository=query.repository,
        issue_number=query.number,
        cluster_id=query.cluster_id,
        eligible_forms=("long_error_block",),
        direct_target_earlier=query.direct_target_earlier,
        first_correct_rank=first,
        direct_target_rank=direct,
        top10=tuple(ranked[:10]),
        config_hash=config_hash,
    )


def _bm25_lists(
    dataset: EvaluationDataset,
    corpora: dict[str, RepositoryCorpus],
    queries: tuple[LongErrorQuery, ...],
    setting: Any,
) -> dict[tuple[str, str, str], list[int]]:
    result: dict[tuple[str, str, str], list[int]] = {}
    for repo in sorted(dataset.repositories):
        corpus = corpora[repo]
        own = [query for query in queries if query.repository == repo]
        ordered = sorted(own, key=lambda query: (query.number,))
        state = ReplayState(corpus, setting)
        for query in sorted(
            ordered, key=lambda item: (corpus.by_number[item.number].created_at, item.number)
        ):
            issue = corpus.by_number[query.number]
            state.advance_before(issue.created_at)
            terms = cached_tokens(setting.tokenizer, query.text)
            numbers, score_rows = state.scores_grid_dense(terms, [(setting.k1, setting.b)])
            ranked = rank_scores(numbers, score_rows[0])
            result[("replay", repo, str(query.number))] = [int(number) for number, _ in ranked]
        issues = corpus.issues
        snapshot = SnapshotIndex(
            numbers=[issue.number for issue in issues],
            title_tokens=[
                cached_tokens(setting.tokenizer, issue.current_title) for issue in issues
            ],
            body_tokens=[
                cached_tokens(setting.tokenizer, issue.current_body or "") for issue in issues
            ],
            setting=setting,
        )
        positions = {number: position for position, number in enumerate(snapshot.numbers)}
        for query in ordered:
            issue = corpus.by_number[query.number]
            candidates = tuple(item.number for item in issues if item.created_at < issue.created_at)
            all_scores = snapshot.score_array(cached_tokens(setting.tokenizer, query.text))
            candidate_scores = np.asarray(
                [all_scores[positions[number]] for number in candidates], dtype=np.float64
            )
            ranked = rank_scores(np.asarray(candidates, dtype=np.int64), candidate_scores)
            result[("snapshot", repo, str(query.number))] = [int(number) for number, _ in ranked]
    return result


def _dense_lists(
    indexes: dict[int, DenseIndex],
    dataset: EvaluationDataset,
    documents: dict[tuple[str, int, str], Any],
    queries: tuple[LongErrorQuery, ...],
) -> dict[tuple[int, str, str, int], list[int]]:
    result: dict[tuple[int, str, str, int], list[int]] = {}
    for dense_index, index in indexes.items():
        rows = {digest: row for row, digest in enumerate(index.text_digests)}
        for query in queries:
            query_row = rows.get(text_digest(query.text))
            if query_row is None:
                raise KeyError("long-error query has no dense vector")
            for mode in ("replay", "snapshot"):
                docs = documents[(query.repository, query.number, mode)]
                valid = [
                    (int(number), digest)
                    for number, digest in zip(docs.numbers.tolist(), docs.digests, strict=True)
                    if digest is not None
                ]
                if not valid:
                    result[(dense_index, mode, query.repository, query.number)] = []
                    continue
                vectors = index.vectors[[rows[digest] for _, digest in valid]].astype(np.float64)
                scores = vectors @ index.vectors[query_row].astype(np.float64)
                rounded = np.round(scores, 6)
                numbers = np.asarray([number for number, _ in valid], dtype=np.int64)
                order = np.lexsort((numbers, -rounded))
                result[(dense_index, mode, query.repository, query.number)] = [
                    int(number) for number in numbers[order]
                ]
    return result


def _summary(outcomes: dict[str, list[QueryOutcome]]) -> dict[str, Any]:
    per_repository = {repo: aggregate_metrics(values) for repo, values in outcomes.items()}
    pooled = aggregate_metrics(tuple(value for values in outcomes.values() for value in values))
    metrics = ("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10", "mrr_at_10", "direct_hit_at_5")
    average = {
        key: sum(float(per_repository[repo][key]) for repo in per_repository) / len(per_repository)
        for key in metrics
    }
    return {"per_repository": per_repository, "pooled": pooled, "average": average}


def main() -> int:
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    engine = make_engine(load_settings().evaluation_database_url)
    corpora = {repo: load_corpus(engine, repo) for repo in sorted(dataset.repositories)}
    engine.dispose()
    selection = select_long_error_queries(dataset, corpora)
    queries = selection.queries
    documents = candidate_dense_documents(corpora, dataset)
    results = json.loads(Path("runs/r2b/results.json").read_text())
    final_dense_index = int(results["final_dense_setting_index"])
    final_hybrid = results["final_hybrid"]
    hybrid_dense_index = int(final_hybrid["dense_index"])
    bm25_setting = all_settings(("A", "B2"))[60]

    indexes: dict[int, DenseIndex] = {}
    for setting in DENSE_SETTINGS:
        if setting.index in {final_dense_index, hybrid_dense_index}:
            config = dense_index_config(setting, MODEL_SPECS[setting.model])
            indexes[setting.index] = load_dense_index(INDEX_ROOT, config)
    bm25 = _bm25_lists(dataset, corpora, queries, bm25_setting)
    dense = _dense_lists(indexes, dataset, documents, queries)
    modes = ("replay", "snapshot")
    systems: dict[str, dict[str, Any]] = {
        "bm25": {mode: defaultdict(list) for mode in modes},
        "dense": {mode: defaultdict(list) for mode in modes},
        "hybrid": {mode: defaultdict(list) for mode in modes},
    }
    for query in queries:
        for mode in modes:
            key = (
                "replay" if mode == "replay" else "snapshot",
                query.repository,
                str(query.number),
            )
            bm = bm25[key]
            dense_ranked = dense[(final_dense_index, mode, query.repository, query.number)]
            hybrid_dense_ranked = dense[(hybrid_dense_index, mode, query.repository, query.number)]
            systems["bm25"][mode][query.repository].append(_outcome(query, bm, "r2a1-bm25-60"))
            systems["dense"][mode][query.repository].append(
                _outcome(query, dense_ranked, indexes[final_dense_index].index_key)
            )
            fused = rrf_fuse(
                bm,
                hybrid_dense_ranked,
                k=int(final_hybrid["k"]),
                depth=int(final_hybrid["depth"]),
            )
            systems["hybrid"][mode][query.repository].append(
                _outcome(query, fused, str(final_hybrid["config_hash"]))
            )
    output = {
        "selection": {
            "eligible_by_repository": selection.eligible_by_repository,
            "no_body_by_repository": selection.no_body_by_repository,
            "first_pattern_by_repository": selection.first_pattern_by_repository,
            "too_short_by_repository": selection.too_short_by_repository,
            "selected_by_repository": selection.selected_by_repository,
            "total_selected": len(queries),
            "cap_applied": selection.cap_applied,
            "cap_original_total": selection.cap_original_total,
        },
        "final_dense_setting_index": final_dense_index,
        "final_hybrid": final_hybrid,
        "final_bm25_setting_index": 60,
        "systems": {
            system: {mode: _summary(dict(values)) for mode, values in by_mode.items()}
            for system, by_mode in systems.items()
        },
        "issue_numbers_by_mode": {
            system: {
                mode: {
                    repo: [outcome.issue_number for outcome in values]
                    for repo, values in by_mode.items()
                }
                for mode, by_mode in by_system.items()
            }
            for system, by_system in systems.items()
        },
    }
    Path("runs/r2b/long-error.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    for mode in modes:
        for system in ("bm25", "dense", "hybrid"):
            metrics = output["systems"][system][mode]["pooled"]
            print(
                mode,
                system,
                "n",
                metrics["n"],
                "hit5",
                round(float(metrics["hit_at_5"]), 4),
                "mrr10",
                round(float(metrics["mrr_at_10"]), 4),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
