from __future__ import annotations

import hashlib
import threading
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from sqlalchemy import event, insert, update
from sqlalchemy.engine import Engine

import issuesense.embeddings.index as index_module
import issuesense.embeddings.registry as registry_module
from issuesense.contracts import (
    IndexStatus,
    RetrieverName,
    RetrieverUnavailableError,
    SearchRequest,
)
from issuesense.embeddings.index import (
    build_dense_index,
    dense_index_config,
    index_directory,
)
from issuesense.embeddings.product import build_product_dense, product_index_root
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.runtime import ModelRuntime, resolve_device
from issuesense.embeddings.texts import document_text, text_digest
from issuesense.errors import IssueSenseError
from issuesense.evaluation.fingerprint import fingerprint_repository
from issuesense.evaluation.search import content_fingerprint_repository
from issuesense.models import EmbeddingIndex, Issue, Repository
from issuesense.retrieval import dense as dense_module
from issuesense.retrieval.dense import DenseRetriever
from issuesense.services import DefaultSearchService
from tests.contract_fakes import FIXTURE_REPOSITORY, FakeRetriever, fixture_summaries
from tests.factories import T4
from tests.stub_source import StubSource
from tests.test_api_support import UnavailableRetriever
from tests.test_ingest import _issues, _service
from tests.test_services_search import MemoryRepository

REPO = "org/repo"
SETTING = DENSE_SETTINGS[0]
T0 = datetime(2025, 1, 1, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)


class _StubRuntime:
    device = "cpu"

    def token_lengths(self, texts: list[str], *, batch_size: int = 256) -> np.ndarray:
        return np.ones(len(texts), dtype=np.int64)

    def embed(self, texts: list[str], *, budget: int, batch_size: int = 8) -> np.ndarray:
        rows = []
        for _text in texts:
            value = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
            value[0] = 1.0
            rows.append(value)
        return np.stack(rows)


def _seed(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, int]]:
    monkeypatch.setattr(dense_module, "verify_model_files", lambda *args, **kwargs: ())
    issue_specs = [
        (1, "alpha title", "alpha body"),
        (2, "beta title", "beta body"),
        (3, "gamma title", "gamma body"),
    ]
    with engine.begin() as connection:
        repository_id = connection.execute(
            insert(Repository)
            .values(node_id="R", owner="org", name="repo")
            .returning(Repository.id)
        ).scalar_one()
        issue_ids = {}
        for number, title, body in issue_specs:
            issue_ids[str(number)] = int(
                connection.execute(
                    insert(Issue)
                    .values(
                        repository_id=repository_id,
                        node_id=f"I{number}",
                        number=number,
                        title=title,
                        body=body,
                        state="OPEN",
                        created_at=T0,
                        updated_at=T0,
                        url=f"https://example.test/{number}",
                        title_recovery="unchanged",
                        body_recovery="unchanged",
                        content_digest=hashlib.sha256(f"{number}".encode()).hexdigest(),
                        last_seen_at=T0,
                    )
                    .returning(Issue.id)
                ).scalar_one()
            )
        issue_rows = (
            connection.execute(Issue.__table__.select().where(Issue.repository_id == repository_id))
            .mappings()
            .all()
        )
    texts = {
        text_digest(document_text(str(row["title"]), str(row["body"]))): document_text(
            str(row["title"]), str(row["body"])
        )
        for row in issue_rows
    }
    config = dense_index_config(SETTING, SETTING.model_spec)
    root = tmp_path / "indexes"

    def embed(batch: object) -> np.ndarray:
        values = list(cast(list[str], batch))
        rows = []
        for _text in values:
            vector = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
            vector[0] = 1.0
            rows.append(vector)
        return np.stack(rows)

    build_dense_index(root, config, texts, embed, batch_size=2)
    content = content_fingerprint_repository(engine, REPO)
    with engine.begin() as connection:
        connection.execute(
            insert(EmbeddingIndex).values(
                repository_id=repository_id,
                index_key=next(
                    iter(index_directory(root, config).glob("manifest.json"))
                ).parent.name,
                config=config,
                dimensions=SETTING.model_spec.dimensions,
                content_fingerprint=content.fingerprint,
                issue_count=len(texts),
                status="ready",
            )
        )
    return root, issue_ids


def _retriever(engine: Engine, root: Path, device: str | None = "cpu") -> DenseRetriever:
    return DenseRetriever(
        engine,
        SETTING,
        index_root=root,
        models_dir=root,
        device=device,
    )


def _started_loader(
    monkeypatch: pytest.MonkeyPatch,
    started: threading.Event,
    release: threading.Event,
    captured: dict[str, object],
) -> None:
    def fake_load(spec: object, *, device: str | None = None) -> ModelRuntime:
        captured["device"] = device
        started.set()
        if not release.wait(5):
            raise RuntimeError("test release timeout")
        return cast(ModelRuntime, _StubRuntime())

    monkeypatch.setattr(dense_module, "load_runtime", fake_load)


def test_dense_readiness_is_loading_in_background_then_ready(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _seed(clean_db, tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()
    captured: dict[str, object] = {}
    _started_loader(monkeypatch, started, release, captured)
    monkeypatch.delenv("ISSUESENSE_DENSE_DEVICE", raising=False)
    monkeypatch.setattr(dense_module, "resolve_device", lambda device=None: "cpu")
    retriever = _retriever(clean_db, root, device=None)

    assert retriever.readiness(REPO).status is IndexStatus.LOADING
    assert started.wait(3)
    assert retriever.readiness(REPO).status is IndexStatus.LOADING
    release.set()
    ready = retriever.wait_until_ready(REPO, timeout=5)
    assert ready.status is IndexStatus.READY
    assert ready.issue_count == 3
    assert captured["device"] == "cpu"


def test_dense_ready_state_ignores_last_seen_but_not_title_change(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, issue_ids = _seed(clean_db, tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()
    captured: dict[str, object] = {}
    _started_loader(monkeypatch, started, release, captured)
    release.set()
    retriever = _retriever(clean_db, root)
    assert retriever.wait_until_ready(REPO, timeout=5).status is IndexStatus.READY

    before_full = fingerprint_repository(clean_db, REPO).fingerprint
    before_content = content_fingerprint_repository(clean_db, REPO).fingerprint
    with clean_db.begin() as connection:
        connection.execute(update(Issue).where(Issue.id == issue_ids["1"]).values(last_seen_at=T1))
    assert fingerprint_repository(clean_db, REPO).fingerprint != before_full
    assert content_fingerprint_repository(clean_db, REPO).fingerprint == before_content
    assert retriever.readiness(REPO).status is IndexStatus.READY

    with clean_db.begin() as connection:
        connection.execute(
            update(Issue)
            .where(Issue.id == issue_ids["1"])
            .values(title="alpha changed", content_digest="f" * 64)
        )
    assert content_fingerprint_repository(clean_db, REPO).fingerprint != before_content
    assert retriever.readiness(REPO).status is IndexStatus.INCOMPATIBLE
    with pytest.raises(RetrieverUnavailableError):
        retriever.search(REPO, "alpha", limit=3)


def _unit_embed(texts: Sequence[str]) -> np.ndarray:
    rows = []
    for _text in texts:
        value = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
        value[0] = 1.0
        rows.append(value)
    return np.stack(rows)


def test_two_scans_without_content_change_keep_ready_and_title_change_invalidates(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = StubSource(_issues(2))
    first = _service(clean_db, source, page_size=1).ingest("owner/repo", full=True)
    assert first.status == "completed"
    root = tmp_path / "product"
    build_product_dense(clean_db, "owner/repo", SETTING, _unit_embed, index_root=root, batch_size=2)
    retriever = DenseRetriever(
        clean_db,
        SETTING,
        index_root=product_index_root("owner/repo", root),
        models_dir=root,
        device="cpu",
    )
    monkeypatch.setattr(dense_module, "verify_model_files", lambda *args, **kwargs: ())
    started = threading.Event()
    release = threading.Event()
    captured: dict[str, object] = {}
    _started_loader(monkeypatch, started, release, captured)
    release.set()
    assert retriever.wait_until_ready("owner/repo", timeout=5).status is IndexStatus.READY

    old_full = fingerprint_repository(clean_db, "owner/repo").fingerprint
    old_content = content_fingerprint_repository(clean_db, "owner/repo").fingerprint
    second = _service(clean_db, source, page_size=1, now=T4 + timedelta(hours=1)).ingest(
        "owner/repo", full=True
    )
    assert second.status == "completed"
    assert second.inserted == 0 and second.updated == 0
    assert fingerprint_repository(clean_db, "owner/repo").fingerprint != old_full
    assert content_fingerprint_repository(clean_db, "owner/repo").fingerprint == old_content
    assert retriever.readiness("owner/repo").status is IndexStatus.READY

    source.issues[0] = replace(
        source.issues[0], title="Example renamed title", updated_at=T4 + timedelta(hours=2)
    )
    third = _service(clean_db, source, page_size=1, now=T4 + timedelta(hours=2)).ingest(
        "owner/repo", full=True
    )
    assert third.status == "completed"
    assert content_fingerprint_repository(clean_db, "owner/repo").fingerprint != old_content
    assert retriever.readiness("owner/repo").status is IndexStatus.INCOMPATIBLE
    with pytest.raises(RetrieverUnavailableError):
        retriever.search("owner/repo", "Example", limit=3)


def test_wrong_model_revision_budget_or_cleaning_version_is_refused(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _seed(clean_db, tmp_path, monkeypatch)

    wrong_revision = replace(SETTING.model_spec, revision="f" * 40)
    with monkeypatch.context() as context:
        context.setitem(registry_module.MODEL_SPECS, SETTING.model, wrong_revision)
        changed = _retriever(clean_db, root)
        assert changed.readiness(REPO).status is IndexStatus.MISSING
        with pytest.raises(RetrieverUnavailableError):
            changed.search(REPO, "alpha", limit=3)

    wrong_budget = replace(SETTING, budget=SETTING.budget + 1)
    changed = _retriever(clean_db, root)
    changed.setting = wrong_budget
    assert changed.readiness(REPO).status is IndexStatus.MISSING
    with pytest.raises(RetrieverUnavailableError):
        changed.search(REPO, "alpha", limit=3)

    with monkeypatch.context() as context:
        context.setattr(index_module, "CLEANING_VERSION", "different-clean-version")
        changed = _retriever(clean_db, root)
        assert changed.readiness(REPO).status is IndexStatus.MISSING
        with pytest.raises(RetrieverUnavailableError):
            changed.search(REPO, "alpha", limit=3)


def test_dense_readiness_notices_changed_index_without_restart(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _seed(clean_db, tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()
    captured: dict[str, object] = {}
    _started_loader(monkeypatch, started, release, captured)
    release.set()
    retriever = _retriever(clean_db, root)
    assert retriever.wait_until_ready(REPO, timeout=5).status is IndexStatus.READY

    manifest = (
        index_directory(root, dense_index_config(SETTING, SETTING.model_spec)) / "manifest.json"
    )
    stat = manifest.stat()
    import os

    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert retriever.readiness(REPO).status is IndexStatus.LOADING
    assert retriever.wait_until_ready(REPO, timeout=5).status is IndexStatus.READY


def test_cached_readiness_uses_one_small_select(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _seed(clean_db, tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()
    captured: dict[str, object] = {}
    _started_loader(monkeypatch, started, release, captured)
    release.set()
    retriever = _retriever(clean_db, root)
    assert retriever.wait_until_ready(REPO, timeout=5).status is IndexStatus.READY

    statements: list[str] = []

    def before_cursor_execute(
        _conn: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        statements.append(statement)

    event.listen(clean_db, "before_cursor_execute", before_cursor_execute)
    try:
        assert retriever.readiness(REPO).status is IndexStatus.READY
    finally:
        event.remove(clean_db, "before_cursor_execute", before_cursor_execute)
    selects = [item for item in statements if item.lstrip().lower().startswith("select")]
    assert len(selects) == 1


def test_device_auto_without_gpu_and_forced_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from issuesense.embeddings import runtime as runtime_module

    monkeypatch.delenv("ISSUESENSE_DENSE_DEVICE", raising=False)
    monkeypatch.setattr(runtime_module, "_mps_available", lambda: False)
    assert resolve_device() == "cpu"
    monkeypatch.setattr(runtime_module, "_mps_available", lambda: True)
    assert resolve_device() == "mps"
    monkeypatch.setenv("ISSUESENSE_DENSE_DEVICE", "cpu")
    assert resolve_device() == "cpu"
    monkeypatch.setenv("ISSUESENSE_DENSE_DEVICE", "mps")
    monkeypatch.setattr(runtime_module, "_mps_available", lambda: False)
    with pytest.raises(IssueSenseError):
        resolve_device()


def test_loading_default_falls_back_to_ready_bm25() -> None:
    default = UnavailableRetriever(RetrieverName.DENSE, IndexStatus.LOADING)
    fallback = FakeRetriever(name=RetrieverName.BM25)
    service = DefaultSearchService(
        default,
        MemoryRepository(fixture_summaries()),
        None,
        fallback_retriever=fallback,
    )
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query="query"))
    assert response.retriever.used is RetrieverName.BM25
    assert response.retriever.fallback_reason is IndexStatus.LOADING
    assert response.results
