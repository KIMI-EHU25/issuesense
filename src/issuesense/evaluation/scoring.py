"""Run one setting over Replay or Snapshot and produce per-query outcomes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from issuesense.evaluation.bm25 import BM25Setting, SnapshotIndex, rank_scores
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
        all_scores = index.raw_scores(terms)
        candidate_scores = [all_scores[positions[number]] for number in candidate_set]
        ranked = rank_scores(candidate_set, candidate_scores)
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
            for index, setting in variants:
                ranked = [
                    number for number, _score in state.ranked(terms, k1=setting.k1, b=setting.b)
                ]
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
        positions = {number: position for position, number in enumerate(index_obj.numbers)}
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
                all_scores = index_obj.raw_scores(terms)
                candidates_for_query = candidates[query.number]
                candidate_scores = [
                    all_scores[positions[number]] for number in candidates_for_query
                ]
                ranked = rank_scores(candidates_for_query, candidate_scores)
                by_form[form].append(
                    _make_outcome(query, [number for number, _ in ranked], setting)
                )
        result[index] = {form: tuple(outcomes) for form, outcomes in by_form.items()}
    return result
