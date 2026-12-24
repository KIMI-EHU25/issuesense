"""R2b natural-text construction and the complete state/query text universe."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from datetime import datetime

from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus, TextState
from issuesense.evaluation.dataset import DatasetQuery, EvaluationDataset
from issuesense.evaluation.long_error import LongErrorQuery, select_long_error_queries
from issuesense.evaluation.tokenizer import tokenizer

CLEANING_VERSION = "r2a-bm25-clean-v1"
TEXT_DIGEST_VERSION = "sha256-utf8-v1"


def clean(text: str | None) -> str:
    """Use the R2a cleaning rule; natural text is neither lowered nor stemmed."""

    return tokenizer("A").clean(text or "").strip()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_text(title: str | None, body: str | None) -> str:
    return (clean(title) + "\n" + clean(body)).strip()


def state_text(state: TextState | None) -> str:
    if state is None or state.is_gap or state.text is None:
        return ""
    return state.text


def creation_query_text(issue: IssueRecord, form: str) -> str:
    title = clean(state_text(issue.creation_state("title")))
    if form == "title":
        return title
    if form != "title_body":
        raise ValueError(f"unknown query form: {form}")
    return (title + "\n" + clean(state_text(issue.creation_state("body")))).strip()


def document_text_at(issue: IssueRecord, moment: datetime) -> str:
    """Document text at the strict Replay time used by R2a BM25."""

    return document_text(
        issue.text_before("title", moment),
        issue.text_before("body", moment),
    )


def snapshot_document_text(issue: IssueRecord) -> str:
    return document_text(issue.current_title, issue.current_body)


def state_at_inclusive(
    issue: IssueRecord, moment: datetime
) -> tuple[TextState | None, TextState | None]:
    """Latest title/body state with valid_from <= moment (state enumeration)."""

    result: list[TextState | None] = []
    for versions in (issue.title_versions, issue.body_versions):
        applicable = [state for state in versions if state.valid_from <= moment]
        result.append(
            max(applicable, key=lambda state: (state.valid_from, state.sequence))
            if applicable
            else None
        )
    return result[0], result[1]


def document_state_texts(corpus: RepositoryCorpus) -> Iterator[str]:
    """All raw document-state slots, including any empty (pilot count source)."""

    for issue in corpus.issues:
        moments = sorted(
            {state.valid_from for state in issue.title_versions}
            | {state.valid_from for state in issue.body_versions}
        )
        for moment in moments:
            title_state, body_state = state_at_inclusive(issue, moment)
            yield document_text(state_text(title_state), state_text(body_state))


def dataset_query_texts(
    dataset: EvaluationDataset,
    corpora: dict[str, RepositoryCorpus],
) -> Iterator[tuple[DatasetQuery, str, str]]:
    """Yield (query, form, text) for every eligible non-long-error query."""

    for query in dataset.queries:
        issue = corpora[query.repository].by_number[query.number]
        for form in ("title", "title_body"):
            if form in query.eligible_forms:
                yield query, form, creation_query_text(issue, form)


def long_error_text(query: LongErrorQuery) -> str:
    return clean(query.text)


def unique_texts(
    texts: Iterable[str],
) -> dict[str, str]:
    """Digest -> text, rejecting digest collisions."""

    result: dict[str, str] = {}
    for text in texts:
        if not text:
            continue
        digest = text_digest(text)
        previous = result.get(digest)
        if previous is not None and previous != text:
            raise ValueError("text digest collision")
        result[digest] = text
    return result


def all_document_texts(corpora: Iterable[RepositoryCorpus]) -> tuple[str, ...]:
    """Return historical and current-snapshot document texts (lexicographic)."""

    texts = {text for corpus in corpora for text in document_state_texts(corpus) if text}
    # Current texts can be absent from every historical state (for example
    # a current snapshot written after its final recorded version). Snapshot
    # needs those texts too, so add one per issue explicitly.
    for corpus in corpora:
        for issue in corpus.issues:
            current = snapshot_document_text(issue)
            if current:
                texts.add(current)
    return tuple(sorted(texts))


def all_query_texts(
    dataset: EvaluationDataset,
    corpora: dict[str, RepositoryCorpus],
) -> dict[tuple[str, int, str], str]:
    """All evaluated query texts keyed by (repository, number, form)."""

    values: dict[tuple[str, int, str], str] = {}
    for query, form, text in dataset_query_texts(dataset, corpora):
        values[(query.repository, query.number, form)] = text
    for long_query in select_long_error_queries(dataset, corpora).queries:
        values[(long_query.repository, long_query.number, "long_error")] = long_error_text(
            long_query
        )
    return values


def all_r2b_texts(
    dataset: EvaluationDataset,
    corpora: dict[str, RepositoryCorpus],
) -> dict[str, str]:
    """The 33,424-text digest map used by the dense vector build/replay."""

    document_texts = all_document_texts(corpora.values())
    query_texts = all_query_texts(dataset, corpora).values()
    return unique_texts([*document_texts, *query_texts])
