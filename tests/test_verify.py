from __future__ import annotations

import random
from dataclasses import replace

from sqlalchemy.engine import Engine

from issuesense.config import Settings
from issuesense.github.models import IssueData
from issuesense.ingest import IngestService
from issuesense.verify import TARGETED_CATEGORIES, verify_repository
from tests.factories import (
    T0,
    T1,
    T2,
    T4,
    make_edit,
    make_issue,
    make_marked,
    make_rename,
    make_target,
    make_unmarked,
)
from tests.stub_source import StubSource


def _settings() -> Settings:
    return Settings(
        database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused",
        test_database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused_test",
        allowed_repositories=("owner/repo",),
        incremental_overlap_seconds=300,
    )


def _issue(number: int) -> IssueData:
    return make_issue(
        node_id=f"I_verify{number}",
        number=number,
        title=f"Example issue {number}",
        body=f"Example body {number}",
        url=f"https://example.test/owner/repo/issues/{number}",
    )


def _ingest(engine: Engine, issues: list[IssueData]) -> StubSource:
    source = StubSource(issues)
    service = IngestService(
        engine,
        source,
        _settings(),
        page_size=25,
        now=lambda: T4,
    )
    result = service.ingest("owner/repo", full=True)
    assert result.status == "completed"
    return source


def test_verify_samples_twenty_with_seed_seven(clean_db: Engine) -> None:
    issues = [_issue(number) for number in range(1, 26)]
    source = _ingest(clean_db, issues)
    result = verify_repository(clean_db, source, "owner/repo")
    expected = tuple(sorted(random.Random(7).sample(list(range(1, 26)), 20)))
    assert result.random_numbers == expected
    assert result.checked == 20
    assert result.mismatches == ()
    assert all(not result.targeted[category] for category in TARGETED_CATEGORIES)
    assert len(source.fetch_by_node_calls) == 20


def test_verify_finds_every_targeted_category_and_reports_no_mismatch(
    clean_db: Engine,
) -> None:
    target = make_target(3, node_id="I_target3", created_at=T0)
    newer_target = make_target(99, node_id="I_target99", created_at=T4)
    issues = [
        make_issue(
            node_id="I_verify1",
            number=1,
            title="Example edited issue",
            body="edited body",
            edits=(make_edit("E1", T0, "edited body"),),
        ),
        make_issue(
            node_id="I_verify2",
            number=2,
            title="Example new title",
            timeline=(make_rename("R1", T1, "Example old title", "Example new title"),),
        ),
        make_issue(
            node_id="I_verify3",
            number=3,
            timeline=(
                make_marked("M1", T1, target),
                make_unmarked("U1", T2, target),
            ),
        ),
        make_issue(
            node_id="I_verify4",
            number=4,
            duplicate_of=newer_target,
        ),
        make_issue(
            node_id="I_verify5",
            number=5,
            body="current body",
            edits=(
                make_edit("E5a", T0, "old body"),
                make_edit("E5b", T1, None),
                make_edit("E5c", T2, "current body"),
            ),
        ),
    ]
    source = _ingest(clean_db, issues)
    result = verify_repository(clean_db, source, "owner/repo")
    assert result.mismatches == ()
    assert result.targeted == {
        "edited": (1, 5),
        "renamed": (2,),
        "unmarked_duplicate": (3,),
        "newer_target": (4,),
        "incomplete_history": (5,),
    }


def test_verify_reports_changed_content_without_leaking_text(
    clean_db: Engine,
) -> None:
    source = _ingest(clean_db, [_issue(1)])
    source.issues = [replace(source.issues[0], title="Changed after ingestion")]
    result = verify_repository(clean_db, source, "owner/repo")
    areas = {mismatch.area for mismatch in result.mismatches}
    assert "issue_fields" in areas
    assert "text_versions" in areas
    assert all(mismatch.issue_number == 1 for mismatch in result.mismatches)


def test_verify_reports_missing_fetched_issue(clean_db: Engine) -> None:
    source = _ingest(clean_db, [_issue(1)])
    source.issues = []
    result = verify_repository(clean_db, source, "owner/repo")
    assert [(item.issue_number, item.area) for item in result.mismatches] == [(1, "fetch_missing")]
