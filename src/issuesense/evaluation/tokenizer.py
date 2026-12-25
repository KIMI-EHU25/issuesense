"""Versioned clean text tokenization for BM25 retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

import Stemmer  # type: ignore[import-not-found]

TOKENIZER_VERSIONS = ("A", "B", "B2")

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ISSUE_REFERENCE_RE = re.compile(r"(?:https?://github\.com/\S+/(?:issues|pull)/\d+\S*)|#\d+")
_WORD_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
# This is the identifier-part expression from the initial baseline pilot. It is
# used only for tokenizer B, except that whole version numbers bypass it.
_IDENTIFIER_PART_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_VERSION_RE = re.compile(
    r"^(?:[vV]\d+(?:\.\d+)*(?:[-+][A-Za-z0-9.-]+)?|\d+(?:\.\d+)+(?:[-+]?[A-Za-z0-9.+-]*)?)$"
)
_B2_VERSION_PREFIX_RE = re.compile(r"^(?:\d+\.\d|[vV]\d)")
_B2_SEPARATOR_RE = re.compile(r"[._-]+")
_B2_CASE_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def b2_parts(word: str) -> list[str]:
    """Return the added B2 pieces, before lower-casing and stemming."""

    if _B2_VERSION_PREFIX_RE.match(word):
        return []
    pieces: list[str] = []
    for separator_piece in _B2_SEPARATOR_RE.split(word):
        if not separator_piece:
            continue
        pieces.extend(piece for piece in _B2_CASE_RE.split(separator_piece) if piece)
    return pieces if len(pieces) > 1 else []


@dataclass(frozen=True)
class Tokenizer:
    """One named tokenizer version; both share the initial baseline cleaning and
    whole-word stem."""

    version: str

    def __post_init__(self) -> None:
        if self.version not in TOKENIZER_VERSIONS:
            raise ValueError(f"unknown tokenizer version: {self.version}")

    def tokenize(self, text: str | None) -> list[str]:
        cleaned = self.clean(text)
        tokens: list[str] = []
        for word in _WORD_RE.findall(cleaned):
            word = word.strip(".-")
            if not word:
                continue
            tokens.append(_stem(word.lower()))
            if self.version == "B" and not _VERSION_RE.fullmatch(word):
                parts = _IDENTIFIER_PART_RE.findall(word)
                if len(parts) > 1:
                    tokens.extend(_stem(part.lower()) for part in parts)
            if self.version == "B2":
                tokens.extend(_stem(part.lower()) for part in b2_parts(word))
        return tokens

    def clean(self, text: str | None) -> str:
        cleaned = _HTML_COMMENT_RE.sub(" ", text or "")
        return _ISSUE_REFERENCE_RE.sub(" ", cleaned)


# PyStemmer exposes one English stemmer; its stemWord call is deterministic.
_STEMMER = Stemmer.Stemmer("english")


@cache
def _stem(lowered_word: str) -> str:
    return str(_STEMMER.stemWord(lowered_word))


def tokenizer(version: str) -> Tokenizer:
    return Tokenizer(version)


@cache
def cached_tokens(version: str, text: str) -> tuple[str, ...]:
    return tuple(tokenizer(version).tokenize(text))
