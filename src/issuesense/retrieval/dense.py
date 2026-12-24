"""Contract DenseRetriever backed by one frozen dense index and snapshot vectors."""

from __future__ import annotations

import os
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
    BUILDING_NAME,
    DenseIndex,
    DenseIndexError,
    dense_index_config,
    index_directory,
    index_key_for_config,
    load_dense_index,
)
from issuesense.embeddings.registry import DenseSetting, verify_model_files
from issuesense.embeddings.runtime import ModelRuntime, load_runtime
from issuesense.embeddings.texts import clean, snapshot_document_text, text_digest
from issuesense.errors import IssueSenseError
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.fingerprint import fingerprint_repository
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


@dataclass
class DenseRetriever:
    """A Retriever over the current issue snapshot of one dense setting."""

    engine: Engine
    setting: DenseSetting
    index_root: Path = DEFAULT_INDEX_ROOT
    models_dir: Path | None = None
    device: str = "mps"
    _ready: dict[str, _ReadyState] = field(default_factory=dict, init=False, repr=False)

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

    def _model_is_present(self) -> bool:
        try:
            verify_model_files(self.models_dir or _models_dir(), self.setting.model_spec)
        except IssueSenseError:
            return False
        return True

    def readiness(self, repository: str) -> IndexReadiness:
        cached = self._ready.get(repository)
        if cached is not None:
            return IndexReadiness(
                repository=repository,
                retriever=RetrieverName.DENSE,
                status=IndexStatus.READY,
                index_id=cached.index.index_key,
                issue_count=cached.issue_count,
            )

        def status(value: IndexStatus, issue_count: int | None = None) -> IndexReadiness:
            return IndexReadiness(
                repository=repository,
                retriever=RetrieverName.DENSE,
                status=value,
                index_id=index_key_for_config(self._config())
                if value in {IndexStatus.READY, IndexStatus.INCOMPATIBLE, IndexStatus.LOADING}
                else None,
                issue_count=issue_count,
            )

        if not self._model_is_present():
            return status(IndexStatus.MODEL_MISSING)
        config = self._config()
        directory = index_directory(self.index_root, config)
        if (directory / BUILDING_NAME).exists() and not (directory / "manifest.json").is_file():
            return status(IndexStatus.LOADING)
        if not (directory / "manifest.json").is_file():
            return status(IndexStatus.MISSING)
        try:
            index = load_dense_index(self.index_root, config)
        except DenseIndexError:
            return status(IndexStatus.INCOMPATIBLE)
        with Session(self.engine) as session:
            row = self._embedding_row(session, repository, index.index_key)
            if row is None:
                return status(IndexStatus.MISSING)
            if row.status == "building":
                return status(IndexStatus.LOADING)
            if row.status != "ready" or row.dimensions != index.config["dimensions"]:
                return status(IndexStatus.INCOMPATIBLE)
            try:
                current = fingerprint_repository(self.engine, repository).fingerprint
            except (IssueSenseError, ValueError):
                return status(IndexStatus.INCOMPATIBLE)
            if row.content_fingerprint != current:
                return status(IndexStatus.INCOMPATIBLE)
            ids = self._snapshot_projection(repository)
            if len(ids) != row.issue_count:
                return status(IndexStatus.INCOMPATIBLE)
            return status(IndexStatus.READY, row.issue_count)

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
        """(node_id, number, text_digest) for issues with a non-empty snapshot."""

        corpus = load_corpus(self.engine, repository)
        with Session(self.engine) as session:
            owner, name = repository.split("/", 1)
            rows = session.execute(
                select(Issue.number, Issue.node_id)
                .join(Repository, Repository.id == Issue.repository_id)
                .where(Repository.owner == owner, Repository.name == name)
            ).all()
        node_ids = {int(number): str(node_id) for number, node_id in rows}
        projected: list[tuple[str, str, str]] = []
        for issue in corpus.issues:
            text = snapshot_document_text(issue)
            if text:
                projected.append((node_ids[issue.number], str(issue.number), text_digest(text)))
        return projected

    def _ensure_ready(self, repository: str) -> _ReadyState:
        cached = self._ready.get(repository)
        if cached is not None:
            return cached
        ready = self.readiness(repository)
        if ready.status is not IndexStatus.READY:
            raise RetrieverUnavailableError(ready)
        config = self._config()
        index = load_dense_index(self.index_root, config)
        projection = self._snapshot_projection(repository)
        rows: list[int] = []
        numbers: list[int] = []
        node_ids: list[str] = []
        digest_rows = {digest: row for row, digest in enumerate(index.text_digests)}
        for node_id, number_text, digest in projection:
            row = digest_rows.get(digest)
            if row is None:
                ready = IndexReadiness(
                    repository=repository,
                    retriever=RetrieverName.DENSE,
                    status=IndexStatus.INCOMPATIBLE,
                    index_id=index.index_key,
                    issue_count=ready.issue_count,
                )
                raise RetrieverUnavailableError(ready)
            rows.append(row)
            numbers.append(int(number_text))
            node_ids.append(node_id)
        runtime = load_runtime(self.setting.model_spec, device=self.device)
        state = _ReadyState(
            index=index,
            numbers=np.asarray(numbers, dtype=np.int64),
            node_ids=tuple(node_ids),
            rows=np.asarray(rows, dtype=np.int64),
            runtime=runtime,
            issue_count=len(numbers),
        )
        self._ready[repository] = state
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
