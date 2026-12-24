from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.contracts import (
    EvidenceAvailability,
    IndexStatus,
    ResolutionLabel,
    RetrieverName,
    RetrieverUnavailableError,
    SearchRequest,
)
from issuesense.evaluation.bm25 import all_settings
from issuesense.evaluation.search import build_search_index, index_directory, load_search_index
from issuesense.models import Issue
from issuesense.retrieval import BM25Retriever
from issuesense.services import DefaultSearchService
from issuesense.store import SqlIssueRepository
from tests.test_api_support import (
    make_issue_row,
    seed_repository,
)

SETTING = all_settings()[0]
SLUG = "example/widgets"


def _seed_corpus(engine: Engine) -> None:
    repository_id = seed_repository(engine, SLUG)
    with Session(engine) as session, session.begin():
        session.add_all(
            [
                make_issue_row(
                    repository_id,
                    SLUG,
                    1,
                    title="Widget cache is not cleared after upgrade",
                    body="The widget cache keeps stale entries and memory grows.",
                ),
                make_issue_row(
                    repository_id,
                    SLUG,
                    2,
                    title="Proxy authentication fails",
                    body="Setting the http proxy returns an authentication error.",
                ),
                make_issue_row(
                    repository_id,
                    SLUG,
                    3,
                    title="Installer ignores configuration",
                    body="The installer does not read the configuration file.",
                ),
            ]
        )


def _build(engine: Engine, tmp_path: Path) -> None:
    build_search_index(engine, SLUG, SETTING, index_root=tmp_path)


def test_readiness_and_search_follow_the_contract(clean_db: Engine, tmp_path: Path) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)

    readiness = retriever.readiness(SLUG)
    assert readiness.status is IndexStatus.READY
    assert readiness.retriever is RetrieverName.BM25
    assert readiness.index_id is not None
    assert readiness.issue_count == 3

    result = retriever.search(SLUG, "widget proxy", limit=2)
    assert len(result.items) == 2
    assert result.items[0].issue.number == 2
    assert [item.rank for item in result.items] == [1, 2]
    assert all(item.retriever is RetrieverName.BM25 for item in result.items)
    assert all(item.issue.repository == SLUG for item in result.items)
    assert result.index_id == readiness.index_id
    assert result.query_truncated is False

    limited = retriever.search(SLUG, "widget proxy", limit=1)
    assert len(limited.items) == 1
    empty = retriever.search(SLUG, "zzzznonexistentterm", limit=10)
    assert empty.items == ()
    assert empty.index_id == readiness.index_id


def test_missing_index_is_reported_and_search_raises(clean_db: Engine, tmp_path: Path) -> None:
    _seed_corpus(clean_db)
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    readiness = retriever.readiness(SLUG)
    assert readiness.status is IndexStatus.MISSING
    assert readiness.index_id is None
    assert retriever.file_readiness(SLUG).status is IndexStatus.MISSING
    with pytest.raises(RetrieverUnavailableError) as caught:
        retriever.search(SLUG, "widget", limit=10)
    assert caught.value.readiness.status is IndexStatus.MISSING


def test_manifest_mismatch_after_data_change_is_incompatible(
    clean_db: Engine, tmp_path: Path
) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    repository_id = seed_repository(clean_db, SLUG)
    with Session(clean_db) as session, session.begin():
        session.add(make_issue_row(repository_id, SLUG, 4, title="A new issue arrives"))
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    readiness = retriever.readiness(SLUG)
    assert readiness.status is IndexStatus.INCOMPATIBLE
    with pytest.raises(RetrieverUnavailableError) as caught:
        retriever.search(SLUG, "widget", limit=10)
    assert caught.value.readiness.status is IndexStatus.INCOMPATIBLE


def test_different_setting_is_incompatible(clean_db: Engine, tmp_path: Path) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    other = all_settings()[1]
    assert other.config_hash != SETTING.config_hash
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=other)
    assert retriever.readiness(SLUG).status is IndexStatus.INCOMPATIBLE


def test_corrupt_or_wrong_manifest_is_incompatible(clean_db: Engine, tmp_path: Path) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    manifest_path = index_directory(SLUG, tmp_path) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["repository"] = "example/other"
    manifest_path.write_text(json.dumps(manifest))
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    assert retriever.readiness(SLUG).status is IndexStatus.INCOMPATIBLE

    manifest_path.write_text("{not json")
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    assert retriever.readiness(SLUG).status is IndexStatus.INCOMPATIBLE


def test_index_is_loaded_once(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    original = load_search_index
    calls: list[str] = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(str(args[1]))
        return original(*args, **kwargs)

    monkeypatch.setattr("issuesense.retrieval.bm25.load_search_index", counting)
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    assert retriever.readiness(SLUG).status is IndexStatus.READY
    assert retriever.readiness(SLUG).status is IndexStatus.READY
    assert retriever.search(SLUG, "widget", limit=10).items
    assert retriever.search(SLUG, "proxy", limit=10).items is not None
    assert calls == [SLUG]


def test_missing_index_recovers_without_recreating_retriever(
    clean_db: Engine, tmp_path: Path
) -> None:
    _seed_corpus(clean_db)
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    assert retriever.readiness(SLUG).status is IndexStatus.MISSING
    _build(clean_db, tmp_path)
    assert retriever.readiness(SLUG).status is IndexStatus.READY
    assert retriever.search(SLUG, "widget", limit=10).items


def test_file_readiness_is_never_ready_before_verification(
    clean_db: Engine, tmp_path: Path
) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    assert retriever.file_readiness(SLUG).status is IndexStatus.LOADING
    assert retriever.readiness(SLUG).status is IndexStatus.READY
    assert retriever.file_readiness(SLUG).status is IndexStatus.READY


def test_service_using_real_parts_is_not_a_fixture(clean_db: Engine, tmp_path: Path) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    service = DefaultSearchService(
        BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING),
        SqlIssueRepository(clean_db),
        None,
    )
    response = service.search(SearchRequest(repository=SLUG, query="widget proxy", limit=2))
    assert response.is_fixture is False
    assert response.evidence_available is False
    assert [result.rank for result in response.results] == [1, 2]
    assert response.results[0].issue.ref.number == 2
    assert response.results[0].evidence.availability is EvidenceAvailability.NOT_FETCHED
    assert response.results[0].evidence.labels == (ResolutionLabel.NOT_CHECKED,)
    assert response.retriever.used is RetrieverName.BM25


def test_retriever_does_not_need_issue_text_in_results(clean_db: Engine, tmp_path: Path) -> None:
    _seed_corpus(clean_db)
    _build(clean_db, tmp_path)
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    before = retriever.readiness(SLUG)
    result = retriever.search(SLUG, "proxy error", limit=1)
    assert result.items[0].issue.number == 2
    assert retriever.readiness(SLUG) == before
    with Session(clean_db) as session:
        assert session.query(Issue).count() == 3
