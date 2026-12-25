"""Contract DenseRetriever backed by one frozen dense index and snapshot vectors."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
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
from issuesense.embeddings.index import (
    DenseIndex,
    DenseIndexError,
    dense_index_config,
    index_directory,
    index_key_for_config,
    load_dense_index,
)
from issuesense.embeddings.registry import DenseSetting, verify_model_files
from issuesense.embeddings.runtime import ModelRuntime, load_runtime, resolve_device
from issuesense.embeddings.texts import clean, document_text, text_digest
from issuesense.errors import IssueSenseError
from issuesense.evaluation.search import content_fingerprint_repository
from issuesense.models import EmbeddingIndex, Issue, Repository

DEFAULT_INDEX_ROOT = Path("data/embeddings")


@dataclass
class _ReadyState:
    index: DenseIndex
    numbers: np.ndarray
    node_ids: tuple[str, ...]
    rows: np.ndarray
    runtime: ModelRuntime
    issue_count: int
    content_fingerprint: str
    signature: tuple[tuple[int, int, int, int], ...] | None


@dataclass(frozen=True)
class _Failure:
    status: IndexStatus
    content_fingerprint: str
    signature: tuple[tuple[int, int, int, int], ...] | None


@dataclass
class DenseRetriever:
    """A Retriever over the current issue snapshot of one dense setting."""

    engine: Engine
    setting: DenseSetting
    index_root: Path | None = None
    models_dir: Path | None = None
    device: str | None = None
    _ready: dict[str, _ReadyState] = field(default_factory=dict, init=False, repr=False)
    _loading: set[str] = field(default_factory=set, init=False, repr=False)
    _failures: dict[str, _Failure] = field(default_factory=dict, init=False, repr=False)
    _runtime: ModelRuntime | None = field(default=None, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _runtime_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        # Without a configured folder the retriever reports ``model_missing``.
        if self.models_dir is None:
            with suppress(IssueSenseError):
                self.models_dir = _models_dir()

    @property
    def name(self) -> RetrieverName:
        return RetrieverName.DENSE

    def _config(self) -> dict[str, Any]:
        return dense_index_config(self.setting, self.setting.model_spec)

    def _root(self, repository: str) -> Path:
        if self.index_root is not None:
            return self.index_root
        from issuesense.embeddings.product import product_index_root

        return product_index_root(repository)

    def _model_is_present(self) -> bool:
        try:
            verify_model_files(self.models_dir or _models_dir(), self.setting.model_spec)
        except IssueSenseError:
            return False
        return True

    def _current_content_fingerprint(self, repository: str) -> str:
        return content_fingerprint_repository(self.engine, repository).fingerprint

    def _signature(self, repository: str) -> tuple[tuple[int, int, int, int], ...] | None:
        directory = index_directory(self._root(repository), self._config())
        manifest_path = directory / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            vector_name = str(manifest.get("vector_file", "vectors.npy"))
            if Path(vector_name).name != vector_name:
                return None
            paths = (manifest_path, directory / vector_name)
            signature = []
            for path in paths:
                stat = path.stat()
                signature.append((stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except (OSError, ValueError, TypeError):
            return None
        return tuple(signature)

    def _status_readiness(
        self, repository: str, status: IndexStatus, issue_count: int | None = None
    ) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.DENSE,
            status=status,
            index_id=index_key_for_config(self._config())
            if status in {IndexStatus.READY, IndexStatus.INCOMPATIBLE, IndexStatus.LOADING}
            else None,
            issue_count=issue_count,
        )

    def _ready_readiness(self, repository: str, state: _ReadyState) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.DENSE,
            status=IndexStatus.READY,
            index_id=state.index.index_key,
            issue_count=state.issue_count,
        )

    def readiness(self, repository: str) -> IndexReadiness:
        """Cheap validation; heavy model/index loading runs in a background thread.

        A previously ready state is revalidated with one content-fingerprint
        query (the same fingerprint as the BM25 index) and two stat calls. A
        changed database or index invalidates the cached state immediately.
        """

        with self._lock:
            state = self._ready.get(repository)
            loading = repository in self._loading
        if state is not None:
            current_content = self._current_content_fingerprint(repository)
            if (
                current_content == state.content_fingerprint
                and self._signature(repository) == state.signature
            ):
                return self._ready_readiness(repository, state)
            with self._lock:
                if self._ready.get(repository) is state:
                    self._ready.pop(repository, None)
            return self._readiness_without_state(repository, known_content=current_content)
        if loading:
            return self._status_readiness(repository, IndexStatus.LOADING)
        return self._readiness_without_state(repository)

    def _readiness_without_state(
        self, repository: str, *, known_content: str | None = None
    ) -> IndexReadiness:
        with self._lock:
            if repository in self._loading:
                return self._status_readiness(repository, IndexStatus.LOADING)
            failure = self._failures.get(repository)

        # A failure from a worker is cheaply re-checked. A changed data
        # fingerprint or index stat clears it; otherwise report the failure.
        content_fingerprint = known_content
        if failure is not None:
            if content_fingerprint is None:
                content_fingerprint = self._current_content_fingerprint(repository)
            if (
                failure.content_fingerprint == content_fingerprint
                and failure.signature == self._signature(repository)
            ):
                return self._status_readiness(repository, failure.status)
            with self._lock:
                self._failures.pop(repository, None)
            content_fingerprint = None

        if not self._model_is_present():
            return self._status_readiness(repository, IndexStatus.MODEL_MISSING)
        config = self._config()
        directory = index_directory(self._root(repository), config)
        from issuesense.embeddings.product import build_is_active

        building_active = build_is_active(directory)
        if not (directory / "manifest.json").is_file():
            if building_active:
                return self._status_readiness(repository, IndexStatus.LOADING)
            return self._status_readiness(repository, IndexStatus.MISSING)
        try:
            index = load_dense_index(self._root(repository), config)
        except DenseIndexError:
            return self._status_readiness(repository, IndexStatus.INCOMPATIBLE)
        with Session(self.engine) as session:
            row = self._embedding_row(session, repository, index.index_key)
            if row is None:
                return self._status_readiness(repository, IndexStatus.MISSING)
            if row.status == "building":
                if building_active:
                    return self._status_readiness(repository, IndexStatus.LOADING)
                # A stale record must not block forever.  Fall through to the
                # full content check and old-index validation; the worker
                # verifies digest coverage before any use.
            elif row.status != "ready" or row.dimensions != index.config["dimensions"]:
                return self._status_readiness(repository, IndexStatus.INCOMPATIBLE)
            if content_fingerprint is None:
                content_fingerprint = self._current_content_fingerprint(repository)
            if row.content_fingerprint != content_fingerprint:
                return self._status_readiness(repository, IndexStatus.INCOMPATIBLE)
            issue_count = int(row.issue_count)

        with self._lock:
            if repository in self._loading:
                return self._status_readiness(repository, IndexStatus.LOADING)
            self._loading.add(repository)
        thread = threading.Thread(
            target=self._load_worker,
            args=(repository, index.index_key, content_fingerprint, issue_count),
            name=f"dense-load-{repository}",
            daemon=True,
        )
        thread.start()
        return self._status_readiness(repository, IndexStatus.LOADING, issue_count)

    def _runtime_or_load(self) -> ModelRuntime:
        if self._runtime is not None:
            return self._runtime
        with self._runtime_lock:
            if self._runtime is None:
                resolved = resolve_device(self.device)
                self._runtime = load_runtime(self.setting.model_spec, device=resolved)
        return self._runtime

    def _load_worker(
        self,
        repository: str,
        index_key: str,
        content_fingerprint: str,
        issue_count: int,
    ) -> None:
        failure: _Failure | None = None
        try:
            index = load_dense_index(self._root(repository), self._config())
            if index.index_key != index_key:
                raise DenseIndexError("dense index key changed while loading")
            if self._current_content_fingerprint(repository) != content_fingerprint:
                raise DenseIndexError("repository content changed while loading")
            projection = self._snapshot_projection(repository)
            if len(projection) != issue_count:
                raise DenseIndexError("dense issue count does not match the snapshot")
            numbers: list[int] = []
            node_ids: list[str] = []
            rows: list[int] = []
            digest_rows = {digest: row for row, digest in enumerate(index.text_digests)}
            for node_id, number_text, digest in projection:
                row = digest_rows.get(digest)
                if row is None:
                    raise DenseIndexError("required dense text has no stored vector")
                numbers.append(int(number_text))
                node_ids.append(node_id)
                rows.append(row)
            runtime = self._runtime_or_load()
            if self._current_content_fingerprint(repository) != content_fingerprint:
                raise DenseIndexError("repository content changed while loading")
            state = _ReadyState(
                index=index,
                numbers=np.asarray(numbers, dtype=np.int64),
                node_ids=tuple(node_ids),
                rows=np.asarray(rows, dtype=np.int64),
                runtime=runtime,
                issue_count=len(numbers),
                content_fingerprint=content_fingerprint,
                signature=self._signature(repository),
            )
            with self._lock:
                self._ready[repository] = state
                self._failures.pop(repository, None)
        except DenseIndexError:
            failure = _Failure(
                IndexStatus.INCOMPATIBLE,
                content_fingerprint,
                self._signature(repository),
            )
        except (IssueSenseError, ValueError):
            failure = _Failure(
                IndexStatus.MODEL_MISSING
                if not self._model_is_present()
                else IndexStatus.INCOMPATIBLE,
                content_fingerprint,
                self._signature(repository),
            )
        except Exception:
            failure = _Failure(
                IndexStatus.INCOMPATIBLE, content_fingerprint, self._signature(repository)
            )
        finally:
            with self._lock:
                if failure is not None:
                    self._failures[repository] = failure
                self._loading.discard(repository)

    def _embedding_row(self, session: Session, repository: str, index_key: str) -> Any:
        owner, separator, name = repository.partition("/")
        if separator != "/" or not owner or not name:
            return None
        return session.scalar(
            select(EmbeddingIndex)
            .join(Repository, Repository.id == EmbeddingIndex.repository_id)
            .where(
                Repository.owner == owner,
                Repository.name == name,
                EmbeddingIndex.index_key == index_key,
            )
        )

    def _snapshot_projection(self, repository: str) -> list[tuple[str, str, str]]:
        """(node_id, number, digest) for non-empty current issue text only."""

        owner, separator, name = repository.partition("/")
        if separator != "/" or not owner or not name:
            return []
        with Session(self.engine) as session:
            rows = session.execute(
                select(Issue.number, Issue.node_id, Issue.title, Issue.body)
                .join(Repository, Repository.id == Issue.repository_id)
                .where(Repository.owner == owner, Repository.name == name)
                .order_by(Issue.number)
            ).all()
        projected: list[tuple[str, str, str]] = []
        for number, node_id, title, body in rows:
            text = document_text(title, body)
            if text:
                projected.append((str(node_id), str(number), text_digest(text)))
        return projected

    def wait_until_ready(self, repository: str, *, timeout: float = 30.0) -> IndexReadiness:
        """Poll readiness until loading finishes (or the mode is no longer loading)."""

        deadline = time.monotonic() + timeout
        while True:
            ready = self.readiness(repository)
            if ready.status is not IndexStatus.LOADING or time.monotonic() >= deadline:
                return ready
            time.sleep(0.025)

    def _ensure_ready(self, repository: str) -> _ReadyState:
        ready = self.readiness(repository)
        if ready.status is not IndexStatus.READY:
            raise RetrieverUnavailableError(ready)
        with self._lock:
            state = self._ready.get(repository)
        if state is None:  # pragma: no cover - readiness and state are updated together
            raise RetrieverUnavailableError(ready)
        return state

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        state = self._ensure_ready(repository)
        cleaned = clean(query)
        if not cleaned:
            return RetrievalResult(index_id=state.index.index_key, items=())
        length = int(state.runtime.token_lengths([cleaned])[0])
        query_vector = state.runtime.embed([cleaned], budget=self.setting.budget, batch_size=1)[
            0
        ].astype(np.float64)
        scores = np.asarray(
            state.index.vectors[state.rows].astype(np.float64) @ query_vector,
            dtype=np.float64,
        )
        rounded = np.round(scores, 6)
        order = np.lexsort((state.numbers, -rounded))[:limit]
        items = tuple(
            RankedIssue(
                issue=IssueRef(
                    node_id=state.node_ids[int(row)],
                    repository=repository,
                    number=int(state.numbers[int(row)]),
                ),
                rank=rank,
                retriever=RetrieverName.DENSE,
            )
            for rank, row in enumerate(order, start=1)
        )
        return RetrievalResult(
            index_id=state.index.index_key,
            items=items,
            query_truncated=length > self.setting.budget,
        )


def _models_dir() -> Path:
    direct = os.environ.get("ISSUESENSE_MODELS_DIR")
    if direct:
        return Path(direct)
    from issuesense.config import parse_dotenv

    env_path = Path.cwd() / ".env"
    if env_path.exists():
        value = parse_dotenv(env_path).get("ISSUESENSE_MODELS_DIR", "").strip()
        if value:
            return Path(value)
    raise IssueSenseError("ISSUESENSE_MODELS_DIR is not configured")
