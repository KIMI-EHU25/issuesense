"""Count and score the R2a long-error query set with the frozen final setting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.evaluation.bm25 import SnapshotIndex, rank_scores
from issuesense.evaluation.corpus import RepositoryCorpus, load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.final_setting import load_final_setting
from issuesense.evaluation.long_error import LongErrorQuery, select_long_error_queries
from issuesense.evaluation.metrics import (
    QueryOutcome,
    aggregate_metrics,
    first_correct_rank,
    rank_of_number,
)
from issuesense.evaluation.replay import ReplayState
from issuesense.evaluation.tokenizer import cached_tokens


def _outcome(
    query: LongErrorQuery, ranked: list[tuple[int, float]], config_hash: str
) -> QueryOutcome:
    numbers = [number for number, _score in ranked]
    return QueryOutcome(
        repository=query.repository,
        issue_number=query.number,
        cluster_id=query.cluster_id,
        eligible_forms=("long_error_block",),
        direct_target_earlier=query.direct_target_earlier,
        first_correct_rank=first_correct_rank(numbers, query.earlier_cluster_members),
        direct_target_rank=rank_of_number(numbers, query.direct_target),
        top10=tuple(numbers[:10]),
        config_hash=config_hash,
    )


def _replay(
    corpus: RepositoryCorpus, queries: tuple[LongErrorQuery, ...], setting
) -> tuple[QueryOutcome, ...]:  # type: ignore[no-untyped-def]
    by_number = corpus.by_number
    ordered = sorted(
        queries,
        key=lambda query: (by_number[query.number].created_at, query.number),
    )
    state = ReplayState(corpus, setting)
    outcomes = []
    for query in ordered:
        issue = by_number[query.number]
        state.advance_before(issue.created_at)
        terms = cached_tokens(setting.tokenizer, query.text)
        outcomes.append(_outcome(query, state.ranked(terms), setting.config_hash))
    return tuple(outcomes)


def _snapshot(
    corpus: RepositoryCorpus, queries: tuple[LongErrorQuery, ...], setting
) -> tuple[QueryOutcome, ...]:  # type: ignore[no-untyped-def]
    issues = corpus.issues
    index = SnapshotIndex(
        numbers=[issue.number for issue in issues],
        title_tokens=[cached_tokens(setting.tokenizer, issue.current_title) for issue in issues],
        body_tokens=[
            cached_tokens(setting.tokenizer, issue.current_body or "") for issue in issues
        ],
        setting=setting,
    )
    positions = {number: position for position, number in enumerate(index.numbers)}
    outcomes: list[QueryOutcome] = []
    for query in sorted(queries, key=lambda item: item.number):
        created_at = corpus.by_number[query.number].created_at
        candidate_numbers = [issue.number for issue in issues if issue.created_at < created_at]
        all_scores = index.score_array(cached_tokens(setting.tokenizer, query.text))
        ranked = rank_scores(
            candidate_numbers,
            [all_scores[positions[number]] for number in candidate_numbers],
        )
        outcomes.append(_outcome(query, ranked, setting.config_hash))
    return tuple(outcomes)


def _summarise(outcomes_by_repository: dict[str, tuple[QueryOutcome, ...]]) -> dict[str, Any]:
    per_repository = {
        repository: aggregate_metrics(outcomes)
        for repository, outcomes in outcomes_by_repository.items()
    }
    pooled_outcomes = tuple(
        outcome for outcomes in outcomes_by_repository.values() for outcome in outcomes
    )
    pooled = aggregate_metrics(pooled_outcomes)
    metric_names = ("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10", "mrr_at_10", "direct_hit_at_5")
    average = {
        metric: sum(float(per_repository[repo][metric]) for repo in per_repository)
        / len(per_repository)
        for metric in metric_names
    }
    return {
        "per_repository": per_repository,
        "pooled": pooled,
        "average": average,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/dev-v1.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/r2a/long-error.json"))
    args = parser.parse_args()
    engine = make_engine(load_settings().evaluation_database_url)
    dataset = load_dataset(args.dataset)
    setting_index, setting = load_final_setting()
    corpora = {slug: load_corpus(engine, slug) for slug in sorted(dataset.repositories)}
    engine.dispose()
    selection = select_long_error_queries(dataset, corpora)
    queries_by_repository = {
        slug: tuple(query for query in selection.queries if query.repository == slug)
        for slug in sorted(dataset.repositories)
    }
    modes: dict[str, Any] = {}
    per_query: list[dict[str, Any]] = []
    for mode, scorer in (("replay", _replay), ("snapshot", _snapshot)):
        outcomes_by_repository = {
            slug: scorer(corpora[slug], queries_by_repository[slug], setting)
            for slug in sorted(dataset.repositories)
        }
        modes[mode] = _summarise(outcomes_by_repository)
        for repository, outcomes in outcomes_by_repository.items():
            for outcome in outcomes:
                per_query.append(
                    {
                        "mode": mode,
                        "repository": repository,
                        "issue_number": outcome.issue_number,
                        "eligible_forms": list(outcome.eligible_forms),
                        "first_correct_rank": outcome.first_correct_rank,
                        "top10": list(outcome.top10),
                        "direct_target_rank": outcome.direct_target_rank,
                    }
                )
    result: dict[str, Any] = {
        "setting_index": setting_index,
        "config_hash": setting.config_hash,
        "selection": {
            "eligible_by_repository": selection.eligible_by_repository,
            "no_body_by_repository": selection.no_body_by_repository,
            "first_pattern_by_repository": selection.first_pattern_by_repository,
            "too_short_by_repository": selection.too_short_by_repository,
            "selected_by_repository": selection.selected_by_repository,
            "total_selected": len(selection.queries),
            "cap_applied": selection.cap_applied,
            "cap_original_total": selection.cap_original_total,
        },
        "modes": modes,
        "per_query": per_query,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        "long_error "
        f"queries={len(selection.queries)} "
        f"uv={selection.selected_by_repository.get('astral-sh/uv', 0)} "
        f"ruff={selection.selected_by_repository.get('astral-sh/ruff', 0)} "
        f"cap_applied={selection.cap_applied}"
    )
    for mode in ("replay", "snapshot"):
        for repository in sorted(dataset.repositories):
            metrics = modes[mode]["per_repository"][repository]
            print(
                f"{mode} {repository} n={metrics['n']} hit5={metrics['hit_at_5']:.4f} "
                f"mrr10={metrics['mrr_at_10']:.4f}"
            )
        metrics = modes[mode]["pooled"]
        print(
            f"{mode} pooled n={metrics['n']} hit5={metrics['hit_at_5']:.4f} "
            f"mrr10={metrics['mrr_at_10']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
