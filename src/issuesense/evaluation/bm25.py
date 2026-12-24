"""BM25 settings, ranking rules and the bm25s snapshot index."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import bm25s  # type: ignore[import-untyped]
import numpy as np

from issuesense.evaluation.tokenizer import tokenizer

logging.getLogger("bm25s").setLevel(logging.WARNING)

SETTING_SCHEMA = "r2a-bm25-v1"
INDEX_MODES = ("title_body", "title_only")


@dataclass(frozen=True)
class BM25Setting:
    tokenizer: str
    index_mode: str
    title_weight: int | None
    k1: float
    b: float

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": SETTING_SCHEMA,
            "method": "lucene",
            "tokenizer": self.tokenizer,
            "index_mode": self.index_mode,
            "title_weight": self.title_weight,
            "k1": self.k1,
            "b": self.b,
        }

    @cached_property
    def config_hash(self) -> str:
        encoded = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def all_settings(
    tokenizers: Sequence[str] = ("A", "B"),
) -> tuple[BM25Setting, ...]:
    """Return the 72-setting list in protocol order for the chosen tokenizers."""

    settings: list[BM25Setting] = []
    for tokenizer_name in tokenizers:
        for index_mode, title_weight in (
            ("title_body", 1),
            ("title_body", 2),
            ("title_body", 4),
            ("title_only", None),
        ):
            for k1 in (1.2, 0.9, 1.6):
                for b in (0.75, 0.5, 0.25):
                    settings.append(
                        BM25Setting(
                            tokenizer=tokenizer_name,
                            index_mode=index_mode,
                            title_weight=title_weight,
                            k1=k1,
                            b=b,
                        )
                    )
    return tuple(settings)


def indexed_tokens(
    title_tokens: Sequence[str],
    body_tokens: Sequence[str],
    setting: BM25Setting,
) -> list[str]:
    if setting.index_mode == "title_only":
        return list(title_tokens)
    if setting.title_weight is None:
        raise ValueError("title_body setting is missing a title weight")
    return list(title_tokens) * setting.title_weight + list(body_tokens)


def term_counts(tokens: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for term in tokens:
        counts[term] = counts.get(term, 0) + 1
    return counts


def distinct_query_terms(text: str, tokenizer_version: str) -> list[str]:
    return list(dict.fromkeys(tokenizer(tokenizer_version).tokenize(text)))


def rank_scores(
    numbers: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    limit: int | None = None,
) -> list[tuple[int, float]]:
    """Round to 4 decimals, omit zero, sort score desc then issue number asc."""

    if len(numbers) != len(scores):
        raise ValueError("numbers and scores must have equal length")
    return _rank_arrays(
        np.asarray(numbers, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
        limit,
    )


def rank_score_map(
    scores: Mapping[int, float], *, limit: int | None = None
) -> list[tuple[int, float]]:
    """The same ranking rule for an already number-to-score mapping."""

    if not scores:
        return []
    return _rank_arrays(
        np.fromiter(scores.keys(), dtype=np.int64, count=len(scores)),
        np.fromiter(scores.values(), dtype=np.float64, count=len(scores)),
        limit,
    )


def _rank_arrays(
    numbers: np.ndarray,
    scores: np.ndarray,
    limit: int | None,
) -> list[tuple[int, float]]:
    rounded = np.round(scores, 4)
    positive = rounded > 0
    filtered_numbers = numbers[positive]
    filtered_scores = rounded[positive]
    if not len(filtered_numbers):
        return []
    order = np.lexsort((filtered_numbers, -filtered_scores))
    sorted_numbers = filtered_numbers[order]
    sorted_scores = filtered_scores[order]
    if limit is not None:
        sorted_numbers = sorted_numbers[:limit]
        sorted_scores = sorted_scores[:limit]
    return list(zip(sorted_numbers.tolist(), sorted_scores.tolist(), strict=True))


def bm25_term_score(
    *,
    term_frequency: int,
    document_length: int,
    average_length: float,
    document_count: int,
    document_frequency: int,
    k1: float,
    b: float,
) -> float:
    if term_frequency <= 0 or document_frequency <= 0 or average_length <= 0:
        return 0.0
    idf = math.log(1.0 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5))
    denominator = term_frequency + k1 * (1.0 - b + b * document_length / average_length)
    return idf * term_frequency / denominator


class SnapshotIndex:
    """A whole-repository bm25s index from current-snapshot token lists."""

    def __init__(
        self,
        *,
        numbers: Sequence[int],
        title_tokens: Sequence[Sequence[str]],
        body_tokens: Sequence[Sequence[str]],
        setting: BM25Setting,
    ) -> None:
        if not (len(numbers) == len(title_tokens) == len(body_tokens)):
            raise ValueError("snapshot arrays must have equal lengths")
        self.numbers = tuple(numbers)
        self.setting = setting
        self._vocab: dict[str, int] = {}
        ids: list[list[int]] = []
        for title, body in zip(title_tokens, body_tokens, strict=True):
            tokens = indexed_tokens(title, body, setting)
            ids.append([self._vocab.setdefault(term, len(self._vocab)) for term in tokens])
        self._vocab_size = len(self._vocab)
        if ids:
            self._index: bm25s.BM25 | None = bm25s.BM25(
                k1=setting.k1,
                b=setting.b,
                method="lucene",
                dtype="float64",
            )
            self._index.index(
                (ids, self._vocab),
                show_progress=False,
                create_empty_token=False,
            )
        else:
            self._index = None

    @property
    def vocabulary_size(self) -> int:
        return self._vocab_size

    def score_array(self, query_terms: Sequence[str]) -> np.ndarray:
        if self._index is None:
            return np.zeros(0, dtype=np.float64)
        query_ids = list(dict.fromkeys(term for term in query_terms if term in self._vocab))
        if not query_ids:
            return np.zeros(len(self.numbers), dtype=np.float64)
        scores = self._index.get_scores_from_ids([self._vocab[term] for term in query_ids])
        return np.asarray(scores, dtype=np.float64)

    def raw_scores(self, query_terms: Sequence[str]) -> list[float]:
        return [float(value) for value in self.score_array(query_terms)]

    def ranked(self, query_terms: Sequence[str], *, limit: int = 10) -> list[tuple[int, float]]:
        return rank_scores(self.numbers, self.raw_scores(query_terms), limit=limit)

    def save(self, directory: Path) -> None:
        if self._index is None:
            raise ValueError("cannot save an empty snapshot index")
        directory.mkdir(parents=True, exist_ok=True)
        self._index.save(
            str(directory),
            show_progress=False,
            leave_progress=False,
        )
