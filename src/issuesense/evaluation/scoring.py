"""Run one setting over Replay or Snapshot and produce per-query outcomes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from issuesense.evaluation.bm25 import BM25Setting, SnapshotIndex, rank_score_map, rank_scores
from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus
from issuesense.evaluation.dataset import DatasetQuery
from issuesense.evaluation.metrics import (
    QueryOutcome,
    first_correct_rank,
    rank_of_number,
)
from issuesense.evaluation.replay import ReplayState
from issuesense.evaluation.tokenizer import cached_tokens

QUERY_FORMS = ("title", "title_body")


def query_text(issue: IssueRecord, form: str) -> str:
    title_state = issue.creation_state("title")
    title = _state_text(title_state)
    if form == "title":
        return title
    if form == "title_body":
        body_state = issue.creation_state("body")
        return title + "\n" + _state_text(body_state)
    raise ValueError(f"unknown query form: {form}")


def _state_text(state: object) -> str:
    if state is None:
        return ""
    text = getattr(state, "text", None)
    is_gap = getattr(state, "is_gap", True)
    if is_gap or text is None:
        return ""
    return str(text)


def candidate_numbers(corpus: RepositoryCorpus, query: DatasetQuery) -> tuple[int, ...]:
    query_issue = corpus.by_number[query.number]
    return tuple(
        issue.number for issue in corpus.issues if issue.created_at < query_issue.created_at
    )


def candidate_map(
    corpus: RepositoryCorpus, queries: Sequence[DatasetQuery]
) -> dict[int, tuple[int, ...]]:
    return {query.number: candidate_numbers(corpus, query) for query in queries}


def _make_outcome(
    query: DatasetQuery,
    ranked_numbers: Sequence[int],
    setting: BM25Setting,
) -> QueryOutcome:
    return QueryOutcome(
        repository=query.repository,
        issue_number=query.number,
        cluster_id=query.cluster_id,
        eligible_forms=query.eligible_forms,
        direct_target_earlier=query.direct_target_earlier,
        first_correct_rank=first_correct_rank(ranked_numbers, query.earlier_cluster_members),
        direct_target_rank=rank_of_number(ranked_numbers, query.direct_target),
        top10=tuple(ranked_numbers[:10]),
        config_hash=setting.config_hash,
    )


def replay_outcomes(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    setting: BM25Setting,
    form: str,
) -> tuple[QueryOutcome, ...]:
    selected = [
        query
        for query in queries
        if query.repository == corpus.slug and form in query.eligible_forms
    ]
    by_number = corpus.by_number
    selected.sort(key=lambda query: (by_number[query.number].created_at, query.number))
    state = ReplayState(corpus, setting)
    outcomes: list[QueryOutcome] = []
    for query in selected:
        issue = by_number[query.number]
        state.advance_before(issue.created_at)
        terms = cached_tokens(setting.tokenizer, query_text(issue, form))
        ranked = [number for number, _score in state.ranked(terms)]
        outcomes.append(_make_outcome(query, ranked, setting))
    return tuple(outcomes)


def snapshot_outcomes(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    setting: BM25Setting,
    form: str,
    *,
    candidates: Mapping[int, Sequence[int]] | None = None,
) -> tuple[QueryOutcome, ...]:
    selected = [
        query
        for query in queries
        if query.repository == corpus.slug and form in query.eligible_forms
    ]
    selected.sort(key=lambda query: query.number)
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
    for query in selected:
        issue = corpus.by_number[query.number]
        terms = cached_tokens(setting.tokenizer, query_text(issue, form))
        candidate_set: Sequence[int]
        if candidates is None:
            candidate_set = candidate_numbers(corpus, query)
        else:
            candidate_set = candidates[query.number]
        all_scores = index.score_array(terms)
        candidate_positions = np.fromiter(
            (positions[number] for number in candidate_set),
            dtype=np.int64,
            count=len(candidate_set),
        )
        candidate_scores = all_scores[candidate_positions]
        ranked = rank_scores(np.asarray(candidate_set, dtype=np.int64), candidate_scores)
        outcomes.append(_make_outcome(query, [number for number, _ in ranked], setting))
    return tuple(outcomes)


def replay_outcomes_for_settings(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    settings: Sequence[BM25Setting],
    form: str,
) -> dict[int, tuple[QueryOutcome, ...]]:
    """Evaluate many k1/b variants from one ReplayState per index family."""

    grouped: defaultdict[tuple[str, str, int | None], list[tuple[int, BM25Setting]]] = defaultdict(
        list
    )
    for index, setting in enumerate(settings):
        grouped[(setting.tokenizer, setting.index_mode, setting.title_weight)].append(
            (index, setting)
        )
    result: dict[int, tuple[QueryOutcome, ...]] = {}
    by_number = corpus.by_number
    selected = [
        query
        for query in queries
        if query.repository == corpus.slug and form in query.eligible_forms
    ]
    selected.sort(key=lambda query: (by_number[query.number].created_at, query.number))
    for variants in grouped.values():
        state = ReplayState(corpus, variants[0][1])
        per_index: dict[int, list[QueryOutcome]] = {index: [] for index, _ in variants}
        for query in selected:
            issue = by_number[query.number]
            state.advance_before(issue.created_at)
            terms = cached_tokens(variants[0][1].tokenizer, query_text(issue, form))
            score_maps = state.scores_grid(
                terms, [(setting.k1, setting.b) for _, setting in variants]
            )
            for (index, setting), scores in zip(variants, score_maps, strict=True):
                ranked = [number for number, _score in rank_score_map(scores)]
                per_index[index].append(_make_outcome(query, ranked, setting))
        for index, outcomes in per_index.items():
            result[index] = tuple(outcomes)
    return result


def snapshot_outcomes_for_settings(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    settings: Sequence[BM25Setting],
) -> dict[int, dict[str, tuple[QueryOutcome, ...]]]:
    """Build one current-text bm25s index per setting for both query forms."""

    candidates = candidate_map(corpus, queries)
    issues = corpus.issues
    all_numbers = np.asarray([issue.number for issue in issues], dtype=np.int64)
    positions = {number: position for position, number in enumerate(all_numbers.tolist())}
    candidate_arrays = {
        number: np.asarray(numbers, dtype=np.int64) for number, numbers in candidates.items()
    }
    candidate_positions = {
        number: np.fromiter(
            (positions[value] for value in numbers),
            dtype=np.int64,
            count=len(numbers),
        )
        for number, numbers in candidates.items()
    }
    result: dict[int, dict[str, tuple[QueryOutcome, ...]]] = {}
    for index, setting in enumerate(settings):
        index_obj = SnapshotIndex(
            numbers=[issue.number for issue in issues],
            title_tokens=[
                cached_tokens(setting.tokenizer, issue.current_title) for issue in issues
            ],
            body_tokens=[
                cached_tokens(setting.tokenizer, issue.current_body or "") for issue in issues
            ],
            setting=setting,
        )
        by_form: dict[str, list[QueryOutcome]] = {form: [] for form in QUERY_FORMS}
        for form in QUERY_FORMS:
            selected = [
                query
                for query in queries
                if query.repository == corpus.slug and form in query.eligible_forms
            ]
            selected.sort(key=lambda query: query.number)
            for query in selected:
                issue = corpus.by_number[query.number]
                terms = cached_tokens(setting.tokenizer, query_text(issue, form))
                all_scores = index_obj.score_array(terms)
                candidate_scores = all_scores[candidate_positions[query.number]]
                ranked = rank_scores(candidate_arrays[query.number], candidate_scores)
                by_form[form].append(
                    _make_outcome(query, [number for number, _ in ranked], setting)
                )
        result[index] = {form: tuple(outcomes) for form, outcomes in by_form.items()}
    return result
