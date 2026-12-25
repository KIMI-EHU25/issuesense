"""Build the product dense index from current issue snapshots only."""

from __future__ import annotations

import errno
import os
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # Windows: keyword search must still import and work.
    _fcntl = None  # type: ignore[assignment]

import numpy as np
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from issuesense.embeddings.index import (
    PENDING_MANIFEST_NAME,
    DenseIndex,
    DenseIndexError,
    build_dense_index,
    dense_index_config,
    index_directory,
    index_key_for_config,
    load_dense_index,
    publish_dense_index,
)
from issuesense.embeddings.registry import DenseSetting
from issuesense.embeddings.texts import document_text, text_digest
from issuesense.evaluation.search import content_fingerprint_repository
from issuesense.models import EmbeddingIndex, Issue, IssueEmbedding, Repository

PRODUCT_INDEX_ROOT = Path("data/embeddings-product")
Progress = Callable[[str], None]
BUILD_LOCK_NAME = "BUILDING.lock"


@contextmanager
def _build_lock(directory: Path) -> Iterator[None]:
    """Hold an exclusive advisory lock while this process is building."""

    if _fcntl is None:
        raise DenseIndexError(
            "dense vector building needs fcntl (macOS/Linux); keyword search still works without it"
        )
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory / BUILD_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise DenseIndexError("a dense build is already running for this repository") from exc
        yield
    finally:
        os.close(fd)


def build_is_active(directory: Path) -> bool:
    """Whether another open file description currently holds the build lock."""

    if _fcntl is None:
        return False
    try:
        fd = os.open(directory / BUILD_LOCK_NAME, os.O_RDONLY)
    except OSError:
        return False
    try:
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                return True
            raise
        _fcntl.flock(fd, _fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def product_index_root(repository: str, root: Path = PRODUCT_INDEX_ROOT) -> Path:
    """Directory containing the current product index for one repository."""

    return Path(root) / repository.replace("/", "__")


@dataclass(frozen=True)
class CurrentSnapshotText:
    issue_id: int
    number: int
    text: str
    digest: str


@dataclass(frozen=True)
class BuildResult:
    repository: str
    index_key: str
    issue_count: int
    unique_texts: int
    new_or_changed_texts: int
    reused_texts: int
    build_seconds: float
    index_bytes: int
    already_complete: bool
    db_rows_written: int

    def as_dict(self) -> dict[str, Any]:
        return dict(vars(self))


def current_snapshot_texts(engine: Any, repository: str) -> tuple[CurrentSnapshotText, ...]:
    """Non-empty current title/body text for every issue; no history is read."""

    owner, separator, name = repository.partition("/")
    if not separator:
        raise DenseIndexError("repository must be owner/name")
    with Session(engine) as session:
        rows: Any = session.execute(
            _issue_text_query().where(Repository.owner == owner, Repository.name == name)
        ).all()
        repository_row = session.query(Repository).filter_by(owner=owner, name=name).one_or_none()
        if repository_row is None:
            raise DenseIndexError(f"repository is not stored: {repository}")
        del repository_row
    result = []
    for issue_id, number, title, body in rows:
        text = document_text(title, body)
        if text:
            result.append(
                CurrentSnapshotText(
                    issue_id=int(issue_id),
                    number=int(number),
                    text=text,
                    digest=text_digest(text),
                )
            )
    return tuple(result)


def _issue_text_query() -> Any:
    return (
        select(Issue.id, Issue.number, Issue.title, Issue.body)
        .join(Repository, Repository.id == Issue.repository_id)
        .order_by(Issue.number)
    )


def _embedding_index_row(
    session: Session, repository_id: int, index_key: str
) -> EmbeddingIndex | None:
    return (
        session.query(EmbeddingIndex)
        .filter_by(repository_id=repository_id, index_key=index_key)
        .one_or_none()
    )


def _repository_row(session: Session, repository: str) -> Repository | None:
    owner, separator, name = repository.partition("/")
    if not separator:
        return None
    return session.query(Repository).filter_by(owner=owner, name=name).one_or_none()


def _build_product_dense_locked(
    engine: Any,
    repository: str,
    setting: DenseSetting,
    embed: Callable[[Sequence[str]], np.ndarray],
    *,
    index_root: Path = PRODUCT_INDEX_ROOT,
    batch_size: int = 8,
    progress: Progress | None = None,
    sort_key: Callable[[str], int] | None = None,
    force: bool = False,
) -> BuildResult:
    """Build/refresh one repository's product dense index.

    The file index is always current-text only.  A previous valid index is
    reused by text digest: only new/changed texts are passed to ``embed``.
    The product DB's ``embedding_index`` and ``issue_embedding`` rows are then
    updated to exactly the current snapshot.  Nothing printed contains text.
    """

    config = dense_index_config(setting, setting.model_spec)
    index_key = index_key_for_config(config)
    root = product_index_root(repository, index_root)
    directory = index_directory(root, config)
    started = time.perf_counter()
    current = current_snapshot_texts(engine, repository)
    texts = {item.digest: item.text for item in current}
    if set(texts) != {text_digest(text) for text in texts.values()}:
        raise DenseIndexError("current text digest map is inconsistent")
    content_fingerprint = content_fingerprint_repository(engine, repository).fingerprint

    # Register the build before any model work.  A crash leaves "building",
    # which readiness reports as loading until a later build completes.
    with Session(engine) as session:
        repo_row = _repository_row(session, repository)
        if repo_row is None:
            raise DenseIndexError(f"repository is not stored: {repository}")
        row = _embedding_index_row(session, int(repo_row.id), index_key)
        if row is None:
            row = EmbeddingIndex(
                repository_id=int(repo_row.id),
                index_key=index_key,
                config=dict(config),
                dimensions=int(config["dimensions"]),
                content_fingerprint=content_fingerprint,
                issue_count=len(current),
                status="building",
            )
            session.add(row)
        else:
            row.config = dict(config)
            row.dimensions = int(config["dimensions"])
            row.content_fingerprint = content_fingerprint
            row.issue_count = len(current)
            row.status = "building"
        session.commit()

    previous: DenseIndex | None = None
    if (directory / "manifest.json").is_file() and not force:
        previous = load_dense_index(root, config)
    previous_digests = set(previous.text_digests) if previous is not None else set()
    needed = set(texts) - previous_digests
    already_complete = previous_digests == set(texts)
    done = {"count": 0}

    def counted(batch: Sequence[str]) -> np.ndarray:
        vectors = embed(batch)
        done["count"] += len(batch)
        if progress is not None:
            progress(
                f"embedded {done['count']} of {len(needed)} new/changed texts "
                f"({len(batch)} this batch)"
            )
        return vectors

    built = build_dense_index(
        root,
        config,
        texts,
        counted,
        batch_size=batch_size,
        precomputed=previous,
        precomputed_digests=set(texts) & previous_digests,
        sort_key=sort_key,
        allow_changed_texts=True,
        force=force,
        publish=False,
    )
    content_after = content_fingerprint_repository(engine, repository).fingerprint
    if content_after != content_fingerprint or built.index_key != index_key:
        raise DenseIndexError("repository content changed while the dense index was building")

    row_map = {digest: row for row, digest in enumerate(built.text_digests)}
    desired = {item.issue_id: item.digest for item in current}
    db_rows_written = 0
    with Session(engine) as session:
        repo_row = _repository_row(session, repository)
        assert repo_row is not None
        index_row = _embedding_index_row(session, int(repo_row.id), index_key)
        assert index_row is not None
        existing_rows = dict(
            session.execute(
                select(IssueEmbedding.issue_id, IssueEmbedding.text_digest).where(
                    IssueEmbedding.embedding_index_id == index_row.id
                )
            ).all()
        )
        rows_match = existing_rows == desired
        if not rows_match:
            session.execute(
                delete(IssueEmbedding).where(IssueEmbedding.embedding_index_id == index_row.id)
            )
            insert_rows = [
                {
                    "embedding_index_id": int(index_row.id),
                    "issue_id": item.issue_id,
                    "text_digest": item.digest,
                    "embedding": built.vectors[row_map[item.digest]].tolist(),
                }
                for item in current
            ]
            session.execute(insert(IssueEmbedding), insert_rows)
            db_rows_written = len(insert_rows)
        # Keep the row "building" until the pending manifest is the live one.
        index_row.config = dict(config)
        index_row.dimensions = int(config["dimensions"])
        index_row.content_fingerprint = content_fingerprint
        index_row.issue_count = len(current)
        index_row.status = "building"
        session.commit()

    if (directory / PENDING_MANIFEST_NAME).is_file():
        publish_dense_index(root, config)

    with Session(engine) as session:
        repo_row = _repository_row(session, repository)
        assert repo_row is not None
        index_row = _embedding_index_row(session, int(repo_row.id), index_key)
        assert index_row is not None
        index_row.status = "ready"
        if index_row.completed_at is None:
            index_row.completed_at = datetime.now(UTC)
        session.commit()

    seconds = time.perf_counter() - started
    if progress is not None:
        state = (
            "already complete; no texts embedded"
            if already_complete
            else f"embedded {done['count']} texts"
        )
        progress(f"build complete: {state}; {len(current)} current issues")
    return BuildResult(
        repository=repository,
        index_key=index_key,
        issue_count=len(current),
        unique_texts=len(texts),
        new_or_changed_texts=len(needed) if not already_complete else 0,
        reused_texts=len(set(texts) & previous_digests),
        build_seconds=round(seconds, 2),
        index_bytes=int(built.vectors.nbytes),
        already_complete=already_complete,
        db_rows_written=db_rows_written,
    )


def build_product_dense(
    engine: Any,
    repository: str,
    setting: DenseSetting,
    embed: Callable[[Sequence[str]], np.ndarray],
    *,
    index_root: Path = PRODUCT_INDEX_ROOT,
    batch_size: int = 8,
    progress: Progress | None = None,
    sort_key: Callable[[str], int] | None = None,
    force: bool = False,
) -> BuildResult:
    """Build one repository under an exclusive directory lock."""

    config = dense_index_config(setting, setting.model_spec)
    directory = index_directory(product_index_root(repository, index_root), config)
    with _build_lock(directory):
        return _build_product_dense_locked(
            engine,
            repository,
            setting,
            embed,
            index_root=index_root,
            batch_size=batch_size,
            progress=progress,
            sort_key=sort_key,
            force=force,
        )


__all__ = [
    "PRODUCT_INDEX_ROOT",
    "BuildResult",
    "CurrentSnapshotText",
    "build_is_active",
    "build_product_dense",
    "current_snapshot_texts",
    "product_index_root",
]
