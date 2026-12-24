from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.config import Settings
from issuesense.errors import IssueSenseError
from issuesense.evaluation.bm25 import BM25Setting
from issuesense.evaluation.search import (
    build_search_index,
    format_search_hits,
    load_search_index,
    sanitize_title,
    search_repository,
)
from issuesense.github.models import IssueData
from issuesense.ingest import IngestService
from issuesense.models import Issue
from tests.factories import T0, T4, make_issue
from tests.stub_source import StubSource


def _settings() -> Settings:
    return Settings(
        database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused",
        test_database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused_test",
        allowed_repositories=("owner/repo",),
        incremental_overlap_seconds=300,
    )


def _hostile_issue() -> IssueData:
    return make_issue(
        node_id="I_hostile",
        number=1,
        title="evil \x1b[31mred\x1b[0m \u202eSafe\u200b",
        body="searchable body",
        created_at=T0,
        updated_at=T0,
        url="https://example.test/owner/repo/issues/1",
    )


def test_sanitize_title_removes_escapes_controls_and_invisible_characters() -> None:
    hostile = "evil \x1b[31mred\x1b[0m \u202eSafe\u200b\x00\n\u2066Hidden\u2069\u202c"
    assert sanitize_title(hostile) == "evil red SafeHidden"


def test_search_index_manifest_search_and_hostile_title(clean_db: Engine, tmp_path: Path) -> None:
    setting = BM25Setting("A", "title_body", 1, 1.2, 0.75)
    service = IngestService(clean_db, StubSource([_hostile_issue()]), _settings(), now=lambda: T4)
    assert service.ingest("owner/repo", full=True).inserted == 1
    index_root = tmp_path / "indexes"
    manifest = build_search_index(clean_db, "owner/repo", setting, index_root=index_root)
    assert manifest["tokenizer"] == "A"
    assert manifest["setting"] == setting.as_dict()
    assert manifest["config_hash"] == setting.config_hash
    assert manifest["issue_numbers"] == [1]
    assert len(manifest["data_fingerprint"]) == 64

    hits = search_repository(
        clean_db, "owner/repo", "evil", setting, index_root=index_root, limit=10
    )
    assert len(hits) == 1
    assert hits[0].rank == 1
    assert hits[0].issue_number == 1
    assert hits[0].title == "evil red Safe"
    assert hits[0].state == "OPEN"
    assert "\x1b" not in format_search_hits(hits)
    assert "\u202e" not in format_search_hits(hits)
    assert "\u200b" not in format_search_hits(hits)
    assert load_search_index(clean_db, "owner/repo", setting, index_root=index_root).numbers == (1,)


def test_search_index_refuses_wrong_setting_and_changed_database(
    clean_db: Engine, tmp_path: Path
) -> None:
    setting = BM25Setting("A", "title_body", 1, 1.2, 0.75)
    IngestService(clean_db, StubSource([_hostile_issue()]), _settings(), now=lambda: T4).ingest(
        "owner/repo", full=True
    )
    index_root = tmp_path / "indexes"
    build_search_index(clean_db, "owner/repo", setting, index_root=index_root)

    wrong = BM25Setting("A", "title_body", 2, 1.2, 0.75)
    with pytest.raises(IssueSenseError, match="setting mismatch"):
        load_search_index(clean_db, "owner/repo", wrong, index_root=index_root)

    with Session(clean_db) as session:
        issue = session.scalar(select(Issue))
        assert issue is not None
        issue.title = "changed"
        session.commit()
    with pytest.raises(IssueSenseError, match="fingerprint mismatch"):
        load_search_index(clean_db, "owner/repo", setting, index_root=index_root)
