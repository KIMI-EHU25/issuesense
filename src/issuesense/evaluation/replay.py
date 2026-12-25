"""Exact, time-respecting BM25 scoring over the full version history."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cache

import numpy as np

from issuesense.evaluation.bm25 import (
    BM25Setting,
    distinct_query_terms,
    rank_scores,
    term_counts,
)
from issuesense.evaluation.corpus import RepositoryCorpus
from issuesense.evaluation.tokenizer import tokenizer


@cache
def _token_count_items(tokenizer_version: str, text: str) -> tuple[tuple[str, int], ...]:
    return tuple(term_counts(tokenizer(tokenizer_version).tokenize(text)).items())


@dataclass(frozen=True, slots=True)
class _ReplayEvent:
    at: datetime
    kind_rank: int
    number: int
    sequence: int
    field: str | None
    counts: tuple[tuple[str, int], ...]


class ReplayState:
    """Incremental documents, postings and statistics strictly before a time."""

    def __init__(self, corpus: RepositoryCorpus, setting: BM25Setting) -> None:
        self.setting = setting
        self._events: list[_ReplayEvent] = []
        tokenizer_version = setting.tokenizer
        for issue in corpus.issues:
            self._events.append(
                _ReplayEvent(
                    at=issue.created_at,
                    kind_rank=0,
                    number=issue.number,
                    sequence=-1,
                    field=None,
                    counts=(),
                )
            )
            for version in issue.title_versions:
                self._events.append(
                    _ReplayEvent(
                        at=version.valid_from,
                        kind_rank=1,
                        number=issue.number,
                        sequence=version.sequence,
                        field="title",
                        counts=_token_count_items(tokenizer_version, version.text or ""),
                    )
                )
            if setting.index_mode == "title_body":
                for version in issue.body_versions:
                    self._events.append(
                        _ReplayEvent(
                            at=version.valid_from,
                            kind_rank=2,
                            number=issue.number,
                            sequence=version.sequence,
                            field="body",
                            counts=_token_count_items(tokenizer_version, version.text or ""),
                        )
                    )
            for hole_field, start, _end in issue.history_holes:
                self._events.append(
                    _ReplayEvent(
                        at=start,
                        kind_rank=1 if hole_field == "title" else 2,
                        number=issue.number,
                        sequence=10**6,
                        field=hole_field,
                        counts=(),
                    )
                )
        self._events.sort(
            key=lambda event: (event.at, event.kind_rank, event.number, event.sequence)
        )
        self._position = 0
        self._advanced_to: datetime | None = None
        self._active: set[int] = set()
        self._field_counts: dict[tuple[int, str], dict[str, int]] = {}
        self._doc_counts: dict[int, dict[str, int]] = {}
        self._doc_lengths: dict[int, int] = {}
        self._postings: dict[str, dict[int, int]] = {}
        self._document_count = 0
        self._total_length = 0

    @property
    def document_count(self) -> int:
        return self._document_count

    @property
    def total_length(self) -> int:
        return self._total_length

    @property
    def average_length(self) -> float:
        if self._document_count == 0:
            return 0.0
        return self._total_length / self._document_count

    @property
    def document_numbers(self) -> tuple[int, ...]:
        return tuple(sorted(self._active))

    def contains(self, number: int) -> bool:
        return number in self._active

    def document_length(self, number: int) -> int:
        return self._doc_lengths.get(number, 0)

    def document_frequency(self, term: str) -> int:
        return len(self._postings.get(term, {}))

    def token_frequency(self, number: int, term: str) -> int:
        return self._doc_counts.get(number, {}).get(term, 0)

    def advance_before(self, moment: datetime) -> None:
        if self._advanced_to is not None and moment < self._advanced_to:
            raise ValueError("ReplayState cannot move backwards in time")
        while self._position < len(self._events) and self._events[self._position].at < moment:
            self._apply(self._events[self._position])
            self._position += 1
        self._advanced_to = moment

    def scores(
        self,
        query_terms: Sequence[str],
        *,
        k1: float | None = None,
        b: float | None = None,
    ) -> dict[int, float]:
        """Unrounded scores for documents with at least one matching query term."""

        n_docs = self._document_count
        avg_length = self.average_length
        if n_docs == 0 or avg_length == 0:
            return {}
        effective_k1 = self.setting.k1 if k1 is None else k1
        effective_b = self.setting.b if b is None else b
        scores: dict[int, float] = {}
        for term in dict.fromkeys(query_terms):
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for number, tf in postings.items():
                denominator = tf + effective_k1 * (
                    1.0 - effective_b + effective_b * self._doc_lengths[number] / avg_length
                )
                scores[number] = scores.get(number, 0.0) + idf * tf / denominator
        return scores

    def raw_scores(
        self,
        query_terms: Sequence[str],
        *,
        k1: float | None = None,
        b: float | None = None,
    ) -> list[float]:
        scores = self.scores(query_terms, k1=k1, b=b)
        return [scores.get(number, 0.0) for number in self.document_numbers]

    def scores_grid(
        self,
        query_terms: Sequence[str],
        variants: Sequence[tuple[float, float]],
    ) -> list[dict[int, float]]:
        """Score the same postings for several (k1, b) pairs in one traversal."""

        numbers, scores = self.scores_grid_dense(query_terms, variants)
        return [
            {
                int(number): float(score)
                for number, score in zip(numbers, row, strict=True)
                if score > 0
            }
            for row in scores
        ]

    def scores_grid_dense(
        self,
        query_terms: Sequence[str],
        variants: Sequence[tuple[float, float]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dense variant-major scores for the active documents.

        The additions below follow the same term order and scalar formula as
        ``scores``; NumPy only evaluates the nine k1/b variants together.
        """

        n_docs = self._document_count
        avg_length = self.average_length
        if n_docs == 0 or avg_length == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, np.zeros((len(variants), n_docs), dtype=np.float64)
        numbers = np.fromiter(sorted(self._active), dtype=np.int64, count=n_docs)
        lengths = np.fromiter(
            (self._doc_lengths[int(number)] for number in numbers),
            dtype=np.float64,
            count=n_docs,
        )
        positions = {int(number): position for position, number in enumerate(numbers)}
        k1_values = np.asarray([k1 for k1, _b in variants], dtype=np.float64)
        b_values = np.asarray([b for _k1, b in variants], dtype=np.float64)
        scores = np.zeros((len(variants), n_docs), dtype=np.float64)
        for term in dict.fromkeys(query_terms):
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            doc_numbers = np.fromiter(postings.keys(), dtype=np.int64, count=df)
            doc_positions = np.fromiter(
                (positions[int(number)] for number in doc_numbers),
                dtype=np.int64,
                count=df,
            )
            term_frequencies = np.fromiter(
                (float(value) for value in postings.values()),
                dtype=np.float64,
                count=df,
            )
            denominators = term_frequencies[None, :] + k1_values[:, None] * (
                1.0
                - b_values[:, None]
                + b_values[:, None] * lengths[doc_positions][None, :] / avg_length
            )
            scores[:, doc_positions] += idf * term_frequencies[None, :] / denominators
        return numbers, scores

    def ranked(
        self,
        query_terms: Sequence[str],
        *,
        limit: int | None = None,
        k1: float | None = None,
        b: float | None = None,
    ) -> list[tuple[int, float]]:
        scores = self.scores(query_terms, k1=k1, b=b)
        return rank_scores(list(scores), list(scores.values()), limit=limit)

    def query_terms(self, text: str) -> list[str]:
        return distinct_query_terms(text, self.setting.tokenizer)

    def _apply(self, event: _ReplayEvent) -> None:
        number = event.number
        if event.field is None:
            if number not in self._active:
                self._active.add(number)
                self._document_count += 1
                self._doc_counts[number] = {}
                self._doc_lengths[number] = 0
            return
        if number not in self._active:
            self._active.add(number)
            self._document_count += 1
            self._doc_counts[number] = {}
            self._doc_lengths[number] = 0

        field = event.field
        weight = 1
        if field == "title" and self.setting.index_mode == "title_body":
            if self.setting.title_weight is None:
                raise ValueError("title_body setting is missing a title weight")
            weight = self.setting.title_weight
        old = self._field_counts.get((number, field), {})
        new = dict(event.counts)
        length_delta = (sum(new.values()) - sum(old.values())) * weight
        self._doc_lengths[number] += length_delta
        self._total_length += length_delta
        self._field_counts[(number, field)] = new

        doc_counts = self._doc_counts[number]
        for term in old.keys() | new.keys():
            delta = (new.get(term, 0) - old.get(term, 0)) * weight
            if delta == 0:
                continue
            old_tf = doc_counts.get(term, 0)
            new_tf = old_tf + delta
            if new_tf == 0:
                doc_counts.pop(term, None)
                posting = self._postings[term]
                posting.pop(number, None)
                if not posting:
                    del self._postings[term]
            else:
                doc_counts[term] = new_tf
                self._postings.setdefault(term, {})[number] = new_tf
