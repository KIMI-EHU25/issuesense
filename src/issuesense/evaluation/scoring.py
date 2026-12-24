"""Run one setting over Replay or Snapshot and produce per-query outcomes."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from issuesense.evaluation.bm25 import BM25Setting
from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus
from issuesense.evaluation.dataset import DatasetQuery
from issuesense.evaluation.metrics import QueryOutcome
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


def _make_outcome_from_scores(
    query: DatasetQuery,
    numbers: np.ndarray,
    scores: np.ndarray,
    setting: BM25Setting,
) -> QueryOutcome:
    rounded = np.round(scores, 4)
    positive_indices = np.flatnonzero(rounded > 0)
    top10: tuple[int, ...] = ()
    first_correct: int | None = None
    direct_rank: int | None = None
    if len(positive_indices):
        positive_scores = rounded[positive_indices]
        order = np.argsort(-positive_scores, kind="stable")
        ranked_indices = positive_indices[order]
        top10 = tuple(int(number) for number in numbers[ranked_indices[:10]])
        ranks = np.zeros(len(numbers), dtype=np.int64)
        ranks[ranked_indices] = np.arange(1, len(ranked_indices) + 1, dtype=np.int64)
        correct = np.asarray(query.earlier_cluster_members, dtype=np.int64)
        relevant_positions = np.searchsorted(numbers, correct)
        if len(relevant_positions):
            valid = relevant_positions < len(numbers)
            valid[valid] &= numbers[relevant_positions[valid]] == correct[valid]
            target_ranks = ranks[relevant_positions[valid]]
            target_ranks = target_ranks[target_ranks > 0]
            if len(target_ranks):
                first_correct = int(target_ranks.min())
        direct_position = int(np.searchsorted(numbers, query.direct_target))
        if direct_position < len(numbers) and numbers[direct_position] == query.direct_target:
            direct_rank = int(ranks[direct_position]) or None
    return QueryOutcome(
        repository=query.repository,
        issue_number=query.number,
        cluster_id=query.cluster_id,
        eligible_forms=query.eligible_forms,
        direct_target_earlier=query.direct_target_earlier,
        first_correct_rank=first_correct,
        direct_target_rank=direct_rank,
        top10=top10,
        config_hash=setting.config_hash,
    )


def replay_outcomes(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    setting: BM25Setting,
    form: str,
) -> tuple[QueryOutcome, ...]:
    """Compatibility wrapper; the benchmark path is the settings version."""

    return replay_outcomes_for_settings(corpus, queries, (setting,), form)[0]


def snapshot_outcomes(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    setting: BM25Setting,
    form: str,
) -> tuple[QueryOutcome, ...]:
    """Compatibility wrapper; the benchmark path is the settings version."""

    return snapshot_outcomes_for_settings(corpus, queries, (setting,))[0][form]


def replay_outcomes_for_settings(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    settings: Sequence[BM25Setting],
    form: str,
) -> dict[int, tuple[QueryOutcome, ...]]:
    """Evaluate one query form; retained as the focused compatibility API."""

    by_form = replay_outcomes_for_settings_forms(corpus, queries, settings, (form,))
    return {index: values[form] for index, values in by_form.items()}


def replay_outcomes_for_settings_forms(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    settings: Sequence[BM25Setting],
    forms: Sequence[str],
) -> dict[int, dict[str, tuple[QueryOutcome, ...]]]:
    """Evaluate several query forms from one ReplayState per index family."""

    grouped: defaultdict[tuple[str, str, int | None], list[tuple[int, BM25Setting]]] = defaultdict(
        list
    )
    for index, setting in enumerate(settings):
        grouped[(setting.tokenizer, setting.index_mode, setting.title_weight)].append(
            (index, setting)
        )
    result: dict[int, dict[str, tuple[QueryOutcome, ...]]] = {}
    by_number = corpus.by_number
    selected = [
        query
        for query in queries
        if query.repository == corpus.slug and any(form in query.eligible_forms for form in forms)
    ]
    selected.sort(key=lambda query: (by_number[query.number].created_at, query.number))
    selected_forms = [
        (query, tuple(form for form in forms if form in query.eligible_forms)) for query in selected
    ]
    for variants in grouped.values():
        state = ReplayState(corpus, variants[0][1])
        per_index: dict[int, dict[str, list[QueryOutcome]]] = {
            index: {form: [] for form in forms} for index, _ in variants
        }
        for query, eligible_forms in selected_forms:
            issue = by_number[query.number]
            state.advance_before(issue.created_at)
            for form in eligible_forms:
                terms = cached_tokens(variants[0][1].tokenizer, query_text(issue, form))
                numbers, score_rows = state.scores_grid_dense(
                    terms, [(setting.k1, setting.b) for _, setting in variants]
                )
                for (index, setting), scores in zip(variants, score_rows, strict=True):
                    per_index[index][form].append(
                        _make_outcome_from_scores(query, numbers, scores, setting)
                    )
        for index, by_form in per_index.items():
            result[index] = {form: tuple(outcomes) for form, outcomes in by_form.items()}
    return result


def snapshot_outcomes_for_settings(
    corpus: RepositoryCorpus,
    queries: Sequence[DatasetQuery],
    settings: Sequence[BM25Setting],
) -> dict[int, dict[str, tuple[QueryOutcome, ...]]]:
    """Score current-text variants for both query forms; count terms once."""

    candidates = candidate_map(corpus, queries)
    issues = corpus.issues
    by_number = corpus.by_number
    all_numbers = np.asarray([issue.number for issue in issues], dtype=np.int64)
    positions = {number: position for position, number in enumerate(all_numbers.tolist())}
    candidate_arrays = {
        number: np.sort(np.asarray(numbers, dtype=np.int64))
        for number, numbers in candidates.items()
    }
    candidate_positions = {
        number: np.fromiter(
            (positions[int(value)] for value in numbers),
            dtype=np.int64,
            count=len(numbers),
        )
        for number, numbers in candidate_arrays.items()
    }
    tokens_by_tokenizer: dict[str, tuple[list[tuple[str, ...]], list[tuple[str, ...]]]] = {}
    grouped: defaultdict[tuple[str, str, int | None], list[tuple[int, BM25Setting]]] = defaultdict(
        list
    )
    for index, setting in enumerate(settings):
        grouped[(setting.tokenizer, setting.index_mode, setting.title_weight)].append(
            (index, setting)
        )

    result: dict[int, dict[str, tuple[QueryOutcome, ...]]] = {}
    for (tokenizer_name, index_mode, title_weight), variants in grouped.items():
        if tokenizer_name not in tokens_by_tokenizer:
            tokens_by_tokenizer[tokenizer_name] = (
                [cached_tokens(tokenizer_name, issue.current_title) for issue in issues],
                [cached_tokens(tokenizer_name, issue.current_body or "") for issue in issues],
            )
        title_tokens, body_tokens = tokens_by_tokenizer[tokenizer_name]
        counts_by_doc: list[Counter[str]] = []
        for title, body in zip(title_tokens, body_tokens, strict=True):
            counts = Counter(title)
            if index_mode != "title_only":
                assert title_weight is not None
                for term, value in counts.items():
                    counts[term] = value * title_weight
                counts.update(body)
            counts_by_doc.append(counts)
        lengths = np.asarray([sum(counts.values()) for counts in counts_by_doc], dtype=np.float64)
        average_length = float(np.mean(lengths)) if len(lengths) else 0.0
        postings_docs: dict[str, list[int]] = {}
        postings_tf: dict[str, list[float]] = {}
        for position, counts in enumerate(counts_by_doc):
            for term, value in counts.items():
                postings_docs.setdefault(term, []).append(position)
                postings_tf.setdefault(term, []).append(float(value))
        postings = {
            term: (
                np.asarray(postings_docs[term], dtype=np.int64),
                np.asarray(postings_tf[term], dtype=np.float64),
            )
            for term in postings_docs
        }
        k1_values = np.asarray([setting.k1 for _, setting in variants], dtype=np.float64)
        b_values = np.asarray([setting.b for _, setting in variants], dtype=np.float64)
        by_form: dict[int, dict[str, list[QueryOutcome]]] = {
            index: {form: [] for form in QUERY_FORMS} for index, _setting in variants
        }
        for form in QUERY_FORMS:
            selected = [
                query
                for query in queries
                if query.repository == corpus.slug and form in query.eligible_forms
            ]
            selected.sort(key=lambda query: query.number)
            for query in selected:
                issue = by_number[query.number]
                terms = cached_tokens(tokenizer_name, query_text(issue, form))
                score_rows = np.zeros((len(variants), len(issues)), dtype=np.float64)
                for term in dict.fromkeys(term for term in terms if term in postings):
                    doc_positions, term_frequencies = postings[term]
                    df = len(doc_positions)
                    idf = math.log(1.0 + (len(issues) - df + 0.5) / (df + 0.5))
                    denominators = (
                        k1_values[:, None]
                        * (
                            (1.0 - b_values[:, None])
                            + b_values[:, None] * lengths[doc_positions][None, :] / average_length
                        )
                        + term_frequencies[None, :]
                    )
                    score_rows[:, doc_positions] += idf * term_frequencies[None, :] / denominators
                candidate_numbers_array = candidate_arrays[query.number]
                candidate_scores = score_rows[:, candidate_positions[query.number]]
                for (index, setting), scores in zip(variants, candidate_scores, strict=True):
                    by_form[index][form].append(
                        _make_outcome_from_scores(query, candidate_numbers_array, scores, setting)
                    )
        for index, _setting in variants:
            result[index] = {form: tuple(outcomes) for form, outcomes in by_form[index].items()}
    return result
