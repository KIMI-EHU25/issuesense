"""Persisted bm25s current-snapshot indexes and safe local search output."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bm25s  # type: ignore[import-untyped]
import numpy as np
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.errors import IssueSenseError
from issuesense.evaluation.bm25 import BM25Setting, SnapshotIndex, rank_scores
from issuesense.evaluation.tokenizer import tokenizer
from issuesense.models import Issue, Repository

INDEX_SCHEMA = "issuesense-search-index-v1"
CONTENT_FINGERPRINT_VERSION = "issue-number-content-digest-v1"
INDEX_ROOT = Path("indexes/r2a")
MANIFEST_NAME = "manifest.json"

_ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*?(?:\x07|\x1b\\)|[@-Z\\-_])")
_LINE_BREAKS = re.compile(r"[\t\n\r\v\f\x85\u2028\u2029]+")
_EXTRA_INVISIBLE = frozenset(
    ["\u034f", "\u115f", "\u1160", "\u3164", "\uffa0"]
    + [chr(codepoint) for codepoint in range(0xFE00, 0xFE10)]
)


@dataclass(frozen=True)
class SearchHit:
    rank: int
    issue_number: int
    title: str
    state: str
    link: str
    score: float


@dataclass(frozen=True)
class ContentFingerprint:
    fingerprint: str
    issue_count: int
    issue_numbers: tuple[int, ...]


def content_fingerprint_repository(engine: Engine, repository: str) -> ContentFingerprint:
    """Hash sorted issue-number/content-digest pairs with one text-free query."""

    owner, name = repository.split("/", 1)
    with Session(engine) as session:
        rows = session.execute(
            select(Issue.number, Issue.content_digest)
            .join(Repository, Issue.repository_id == Repository.id)
            .where(Repository.owner == owner, Repository.name == name)
            .order_by(Issue.number)
        ).all()
    digest = hashlib.sha256()
    digest.update(b"issuesense-content-fingerprint-v1\0" + repository.encode("utf-8") + b"\n")
    for number, content_digest in rows:
        digest.update(f"{number}\0{content_digest}\n".encode())
    return ContentFingerprint(
        fingerprint=digest.hexdigest(),
        issue_count=len(rows),
        issue_numbers=tuple(int(number) for number, _content_digest in rows),
    )


def sanitize_title(title: str) -> str:
    """Remove ANSI escapes, controls and Unicode format/invisible characters."""

    text = _ANSI_ESCAPE.sub("", title)
    text = _LINE_BREAKS.sub(" ", text)
    return "".join(
        character
        for character in text
        if character not in _EXTRA_INVISIBLE
        and unicodedata.category(character) not in {"Cc", "Cf", "Cs"}
    )


def index_directory(repository: str, root: Path = INDEX_ROOT) -> Path:
    return root / repository.replace("/", "__")


def build_search_index(
    engine: Engine,
    repository: str,
    setting: BM25Setting,
    *,
    index_root: Path = INDEX_ROOT,
) -> dict[str, Any]:
    from issuesense.evaluation.corpus import load_corpus

    corpus = load_corpus(engine, repository)
    index = SnapshotIndex(
        numbers=[issue.number for issue in corpus.issues],
        title_tokens=[
            tuple(tokenizer(setting.tokenizer).tokenize(issue.current_title))
            for issue in corpus.issues
        ],
        body_tokens=[
            tuple(tokenizer(setting.tokenizer).tokenize(issue.current_body or ""))
            for issue in corpus.issues
        ],
        setting=setting,
    )
    content = content_fingerprint_repository(engine, repository)
    directory = index_directory(repository, index_root)
    if directory.exists():
        shutil.rmtree(directory)
    index.save(directory)
    manifest: dict[str, Any] = {
        "schema": INDEX_SCHEMA,
        "repository": repository,
        "tokenizer": setting.tokenizer,
        "setting": setting.as_dict(),
        "config_hash": setting.config_hash,
        "content_fingerprint": content.fingerprint,
        "content_fingerprint_version": CONTENT_FINGERPRINT_VERSION,
        "issue_count": content.issue_count,
        "issue_numbers": list(index.numbers),
    }
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


@dataclass(frozen=True)
class LoadedSearchIndex:
    repository: str
    setting: BM25Setting
    numbers: tuple[int, ...]
    bm25: bm25s.BM25

    def search_numbers(self, query_text: str, *, limit: int = 10) -> list[tuple[int, float]]:
        terms = tokenizer(self.setting.tokenizer).tokenize(query_text)
        vocabulary = self.bm25.vocab_dict or {}
        seen: set[str] = set()
        query_ids: list[int] = []
        for term in terms:
            if term in seen:
                continue
            seen.add(term)
            token_id = vocabulary.get(term)
            if token_id is not None:
                query_ids.append(int(token_id))
        if not query_ids:
            return []
        scores = np.asarray(self.bm25.get_scores_from_ids(query_ids), dtype=np.float64)
        return rank_scores(self.numbers, scores, limit=limit)


def load_search_index(
    engine: Engine,
    repository: str,
    setting: BM25Setting,
    *,
    index_root: Path = INDEX_ROOT,
) -> LoadedSearchIndex:
    directory = index_directory(repository, index_root)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise IssueSenseError("Search index manifest not found")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        raise IssueSenseError("Search index manifest is invalid") from exc
    if manifest.get("schema") != INDEX_SCHEMA:
        raise IssueSenseError("Search index manifest schema mismatch")
    if manifest.get("repository") != repository:
        raise IssueSenseError("Search index manifest repository mismatch")
    if manifest.get("config_hash") != setting.config_hash:
        raise IssueSenseError("Search index manifest setting mismatch")
    if manifest.get("tokenizer") != setting.tokenizer:
        raise IssueSenseError("Search index manifest tokenizer mismatch")
    if manifest.get("setting") != setting.as_dict():
        raise IssueSenseError("Search index manifest setting mismatch")
    content = content_fingerprint_repository(engine, repository)
    if manifest.get("content_fingerprint_version") != CONTENT_FINGERPRINT_VERSION:
        raise IssueSenseError("Search index manifest fingerprint version mismatch")
    if manifest.get("content_fingerprint") != content.fingerprint:
        raise IssueSenseError("Search index manifest fingerprint mismatch")
    numbers = manifest.get("issue_numbers")
    if not isinstance(numbers, list) or len(numbers) != content.issue_count:
        raise IssueSenseError("Search index manifest document list mismatch")
    if manifest.get("issue_count") != content.issue_count:
        raise IssueSenseError("Search index manifest issue count mismatch")
    try:
        loaded = bm25s.BM25.load(
            str(directory),
            load_vocab=True,
            show_progress=False,
        )
    except Exception as exc:  # library load errors are not all shared base classes
        raise IssueSenseError("Search index data could not be loaded") from exc
    return LoadedSearchIndex(
        repository=repository,
        setting=setting,
        numbers=tuple(int(number) for number in numbers),
        bm25=loaded,
    )


def search_repository(
    engine: Engine,
    repository: str,
    query_text: str,
    setting: BM25Setting,
    *,
    index_root: Path = INDEX_ROOT,
    limit: int = 10,
) -> list[SearchHit]:
    loaded = load_search_index(engine, repository, setting, index_root=index_root)
    return search_loaded(engine, repository, query_text, loaded, limit=limit)


def search_loaded(
    engine: Engine,
    repository: str,
    query_text: str,
    loaded: LoadedSearchIndex,
    *,
    limit: int = 10,
) -> list[SearchHit]:
    """Search a verified loaded index and enrich the top hits from the database."""

    ranked = loaded.search_numbers(query_text, limit=limit)
    if not ranked:
        return []
    with Session(engine) as session:
        owner, name = repository.split("/", 1)
        repository_id = session.scalar(
            select(Repository.id).where(Repository.owner == owner, Repository.name == name)
        )
        if repository_id is None:
            raise IssueSenseError("Repository is not stored")
        rows = session.scalars(
            select(Issue).where(
                Issue.repository_id == repository_id,
                Issue.number.in_([number for number, _ in ranked]),
            )
        ).all()
    by_number = {row.number: row for row in rows}
    hits: list[SearchHit] = []
    for rank, (number, score) in enumerate(ranked, start=1):
        row = by_number.get(number)
        if row is None:
            raise IssueSenseError("Search result is not present in the current database")
        hits.append(
            SearchHit(
                rank=rank,
                issue_number=number,
                title=sanitize_title(row.title),
                state=row.state,
                link=row.url,
                score=score,
            )
        )
    return hits


def format_search_hits(hits: list[SearchHit]) -> str:
    return "\n".join(
        f"{hit.rank}\t{hit.issue_number}\t{hit.title}\t{hit.state}\t{hit.link}" for hit in hits
    )
