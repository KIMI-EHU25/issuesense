"""Thin contract adapter over the existing persisted bm25s title/body index.

The index is loaded and verified once per repository. Verification compares the
manifest with the current data fingerprint through the existing evaluation
loader; this module adds no scoring logic and reads no evidence.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.contracts import (
    IndexReadiness,
    IndexStatus,
    IssueRef,
    RankedIssue,
    RetrievalResult,
    RetrieverName,
    RetrieverUnavailableError,
)
from issuesense.errors import IssueSenseError
from issuesense.evaluation.bm25 import BM25Setting
from issuesense.evaluation.final_setting import load_final_setting
from issuesense.evaluation.search import (
    CONTENT_FINGERPRINT_VERSION,
    INDEX_ROOT,
    INDEX_SCHEMA,
    MANIFEST_NAME,
    LoadedSearchIndex,
    index_directory,
    load_search_index,
)
from issuesense.models import Issue, Repository


@dataclass(frozen=True)
class _ManifestInfo:
    index_id: str
    issue_count: int
    numbers: frozenset[int]
    signature: tuple[int, int]


@dataclass
class _ReadyState:
    loaded: LoadedSearchIndex
    index_id: str
    issue_count: int
    refs: dict[int, IssueRef]
    signature: tuple[int, int]


@dataclass
class _Locks:
    guard: threading.Lock = field(default_factory=threading.Lock)
    per_repository: dict[str, threading.Lock] = field(default_factory=dict)
    loading: set[str] = field(default_factory=set)


class BM25Retriever:
    """Implement :class:`issuesense.contracts.Retriever` for bm25s indexes."""

    def __init__(
        self,
        engine: Engine,
        *,
        index_root: Path = INDEX_ROOT,
        setting: BM25Setting | None = None,
    ) -> None:
        self._engine = engine
        self._index_root = index_root
        self._setting = setting if setting is not None else load_final_setting()[1]
        self._states: dict[str, _ReadyState] = {}
        self._locks = _Locks()

    @property
    def name(self) -> RetrieverName:
        return RetrieverName.BM25

    def readiness(self, repository: str) -> IndexReadiness:
        state = self._cached_state(repository)
        if state is not None:
            return self._ready(repository, state)

        lock = self._repository_lock(repository)
        with self._locks.guard:
            if repository in self._locks.loading:
                return self._status(repository, IndexStatus.LOADING)
        if not lock.acquire(blocking=False):
            return self._status(repository, IndexStatus.LOADING)
        with self._locks.guard:
            self._locks.loading.add(repository)
        try:
            state = self._cached_state(repository)
            if state is not None:
                return self._ready(repository, state)
            new_state, unavailable = self._load(repository)
            if new_state is None:
                assert unavailable is not None
                return unavailable
            with self._locks.guard:
                self._states[repository] = new_state
            return self._ready(repository, new_state)
        finally:
            with self._locks.guard:
                self._locks.loading.discard(repository)
            lock.release()

    def file_readiness(self, repository: str) -> IndexReadiness:
        """Readiness that can be computed without the database.

        A cached, verified index is still ready. Otherwise a manifest that
        looks complete but has not been checked against the data is reported
        as loading, never as ready.
        """

        state = self._cached_state(repository)
        if state is not None:
            return self._ready(repository, state)
        info, unavailable = self._read_manifest(repository)
        if unavailable is not None:
            return unavailable
        assert info is not None
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.BM25,
            status=IndexStatus.LOADING,
            index_id=info.index_id,
            issue_count=info.issue_count,
        )

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        state = self._cached_state(repository)
        if state is None:
            readiness = self.readiness(repository)
            if readiness.status is not IndexStatus.READY:
                raise RetrieverUnavailableError(readiness)
            state = self._cached_state(repository)
            if state is None:  # pragma: no cover - readiness just succeeded
                raise RetrieverUnavailableError(readiness)

        ranked = state.loaded.search_numbers(query, limit=limit)
        items = tuple(
            RankedIssue(
                issue=state.refs[number],
                rank=rank,
                retriever=RetrieverName.BM25,
            )
            for rank, (number, _score) in enumerate(ranked, start=1)
        )
        return RetrievalResult(items=items, index_id=state.index_id)

    # -- internals ---------------------------------------------------------

    def _cached_state(self, repository: str) -> _ReadyState | None:
        with self._locks.guard:
            state = self._states.get(repository)
        if state is None:
            return None
        if self._signature(repository) != state.signature:
            with self._locks.guard:
                self._states.pop(repository, None)
            return None
        return state

    def _signature(self, repository: str) -> tuple[int, int] | None:
        path = index_directory(repository, self._index_root) / MANIFEST_NAME
        try:
            stat = path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _repository_lock(self, repository: str) -> threading.Lock:
        with self._locks.guard:
            return self._locks.per_repository.setdefault(repository, threading.Lock())

    def _ready(self, repository: str, state: _ReadyState) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.BM25,
            status=IndexStatus.READY,
            index_id=state.index_id,
            issue_count=state.issue_count,
        )

    def _status(self, repository: str, status: IndexStatus) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.BM25,
            status=status,
        )

    def _load(self, repository: str) -> tuple[_ReadyState | None, IndexReadiness | None]:
        info, unavailable = self._read_manifest(repository)
        if unavailable is not None:
            return None, unavailable
        assert info is not None
        try:
            loaded = load_search_index(
                self._engine,
                repository,
                self._setting,
                index_root=self._index_root,
            )
        except IssueSenseError:
            return None, self._incompatible(repository, info)
        except ValueError:
            # The repository is not stored, so the manifest cannot fit the data.
            return None, self._incompatible(repository, info)

        refs = self._issue_refs(repository)
        if refs is None or frozenset(refs) != info.numbers:
            return None, self._incompatible(repository, info)
        return (
            _ReadyState(
                loaded=loaded,
                index_id=info.index_id,
                issue_count=info.issue_count,
                refs=refs,
                signature=info.signature,
            ),
            None,
        )

    def _issue_refs(self, repository: str) -> dict[int, IssueRef] | None:
        owner, separator, name = repository.partition("/")
        if not separator:
            return None
        with Session(self._engine) as session:
            rows = session.execute(
                select(Issue.number, Issue.node_id)
                .join(Repository, Repository.id == Issue.repository_id)
                .where(Repository.owner == owner, Repository.name == name)
            ).all()
        return {
            int(number): IssueRef(node_id=node_id, repository=repository, number=int(number))
            for number, node_id in rows
        }

    def _incompatible(self, repository: str, info: _ManifestInfo) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.BM25,
            status=IndexStatus.INCOMPATIBLE,
            index_id=info.index_id,
            issue_count=info.issue_count,
        )

    def _read_manifest(self, repository: str) -> tuple[_ManifestInfo | None, IndexReadiness | None]:
        directory = index_directory(repository, self._index_root)
        manifest_path = directory / MANIFEST_NAME
        try:
            stat = manifest_path.stat()
            raw: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None, self._status(repository, IndexStatus.MISSING)
        except (OSError, ValueError):
            return None, self._status(repository, IndexStatus.INCOMPATIBLE)

        if (
            not isinstance(raw, dict)
            or raw.get("schema") != INDEX_SCHEMA
            or raw.get("repository") != repository
            or raw.get("config_hash") != self._setting.config_hash
            or raw.get("tokenizer") != self._setting.tokenizer
            or raw.get("setting") != self._setting.as_dict()
            or raw.get("content_fingerprint_version") != CONTENT_FINGERPRINT_VERSION
        ):
            return None, self._status(repository, IndexStatus.INCOMPATIBLE)

        issue_count = raw.get("issue_count")
        numbers_raw = raw.get("issue_numbers")
        data_fingerprint = raw.get("content_fingerprint")
        if (
            not isinstance(issue_count, int)
            or issue_count < 0
            or not isinstance(numbers_raw, list)
            or len(numbers_raw) != issue_count
            or not all(isinstance(number, int) for number in numbers_raw)
            or not isinstance(data_fingerprint, str)
            or not isinstance(raw.get("config_hash"), str)
        ):
            return None, self._status(repository, IndexStatus.INCOMPATIBLE)

        index_id = _index_id(config_hash=str(raw["config_hash"]), data_fingerprint=data_fingerprint)
        return (
            _ManifestInfo(
                index_id=index_id,
                issue_count=issue_count,
                numbers=frozenset(int(number) for number in numbers_raw),
                signature=(stat.st_mtime_ns, stat.st_size),
            ),
            None,
        )


def _index_id(*, config_hash: str, data_fingerprint: str) -> str:
    digest = hashlib.sha256(f"{config_hash}:{data_fingerprint}".encode()).hexdigest()
    return f"bm25-{digest[:32]}"
