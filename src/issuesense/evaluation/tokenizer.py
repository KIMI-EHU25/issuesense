"""Versioned clean text tokenization for BM25 retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

import Stemmer  # type: ignore[import-not-found]

TOKENIZER_VERSIONS = ("A", "B")

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ISSUE_REFERENCE_RE = re.compile(r"(?:https?://github\.com/\S+/(?:issues|pull)/\d+\S*)|#\d+")
_WORD_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
# This is the identifier-part expression from the R0 pilot. It is used only
# for tokenizer B, except that whole version numbers bypass it.
_IDENTIFIER_PART_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_VERSION_RE = re.compile(
    r"^(?:[vV]\d+(?:\.\d+)*(?:[-+][A-Za-z0-9.-]+)?|\d+(?:\.\d+)+(?:[-+]?[A-Za-z0-9.+-]*)?)$"
)


@dataclass(frozen=True)
class Tokenizer:
    """One named tokenizer version; both share the R0 cleaning and whole-word stem."""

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
