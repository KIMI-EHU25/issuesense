from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.contracts import IssueState
from issuesense.models import Repository
from issuesense.store import SqlIssueRepository
from tests.test_api_support import (
    make_issue_row,
    query_count,
    seed_issues,
    seed_repository,
)


def test_repositories_returns_counts_dates_and_order(clean_db: Engine) -> None:
    seed_issues(clean_db, "example/widgets", 2)
    seed_issues(clean_db, "example/alpha", 1)
    seed_repository(clean_db, "example/empty")
    with Session(clean_db) as session, session.begin():
        repository = session.scalar(select(Repository).where(Repository.name == "widgets"))
        assert repository is not None
        repository.last_successful_watermark = datetime(2025, 3, 1, tzinfo=UTC)

    repositories = SqlIssueRepository(clean_db).repositories()
    assert [entry.slug for entry in repositories] == [
        "example/alpha",
        "example/empty",
        "example/widgets",
    ]
    by_slug = {entry.slug: entry for entry in repositories}
    assert by_slug["example/widgets"].issue_count == 2
    assert by_slug["example/empty"].issue_count == 0
    assert by_slug["example/widgets"].last_synced_at == datetime(2025, 3, 1, tzinfo=UTC)
    assert by_slug["example/alpha"].last_synced_at is None


def test_get_many_uses_one_query_for_10_and_50_results(clean_db: Engine) -> None:
    refs = seed_issues(clean_db, "example/widgets", 50)
    repository = SqlIssueRepository(clean_db)
    for size in (10, 50):
        with query_count(clean_db) as counter:
            got = repository.get_many([ref.node_id for ref in refs[:size]])
        assert counter.count == 1
        assert len(got) == size
        assert set(got) == {ref.node_id for ref in refs[:size]}


def test_get_many_empty_input_runs_no_query(clean_db: Engine) -> None:
    with query_count(clean_db) as counter:
        assert SqlIssueRepository(clean_db).get_many([]) == {}
    assert counter.count == 0


def test_get_many_ignores_unknown_ids_and_handles_sql_like_input(clean_db: Engine) -> None:
    seed_issues(clean_db, "example/widgets", 2)
    repository = SqlIssueRepository(clean_db)
    got = repository.get_many(
        ["I_seed_example_widgets_1", "I_missing", "x' OR '1'='1", "%'; DROP TABLE issue; --"]
    )
    assert list(got) == ["I_seed_example_widgets_1"]


def test_get_returns_detail_and_none_for_unknown(clean_db: Engine) -> None:
    refs = seed_issues(clean_db, "example/widgets", 2)
    repository = SqlIssueRepository(clean_db)
    detail = repository.get("example/widgets", 1)
    assert detail is not None
    assert detail.summary.ref == refs[0]
    assert detail.summary.state is IssueState.OPEN
    assert detail.body == "Plain body for issue 1"
    assert detail.body_truncated is False
    assert repository.get("example/widgets", 99) is None
    assert repository.get("example/unknown", 1) is None
    assert repository.get("not-a-slug", 1) is None


def test_get_many_returns_all_summary_fields(clean_db: Engine) -> None:
    repository_id = seed_repository(clean_db, "example/widgets")
    with Session(clean_db) as session, session.begin():
        session.add(
            make_issue_row(
                repository_id,
                "example/widgets",
                7,
                node_id="I_fields",
                title="<script>alert('title')</script> and 'quotes'",
                state="CLOSED",
                state_reason="NOT_PLANNED",
                labels=("bug", "needs triage"),
                closed_at=datetime(2025, 1, 5, tzinfo=UTC),
                url="https://github.com/example/widgets/issues/7",
            )
        )
    summary = SqlIssueRepository(clean_db).get_many(["I_fields"])["I_fields"]
    assert summary.title.startswith("<script>")
    assert summary.state is IssueState.CLOSED
    assert summary.state_reason == "NOT_PLANNED"
    assert summary.labels == ("bug", "needs triage")
    assert summary.closed_at == datetime(2025, 1, 5, tzinfo=UTC)
    assert summary.url == "https://github.com/example/widgets/issues/7"
    assert summary.ref.number == 7


def test_body_truncated_reports_incomplete_stored_text(clean_db: Engine) -> None:
    repository_id = seed_repository(clean_db, "example/widgets")
    with Session(clean_db) as session, session.begin():
        session.add_all(
            [
                make_issue_row(repository_id, "example/widgets", 1),
                make_issue_row(
                    repository_id,
                    "example/widgets",
                    2,
                    details_complete=False,
                    body="partial",
                ),
                make_issue_row(
                    repository_id,
                    "example/widgets",
                    3,
                    body_recovery="incomplete",
                    body="recovered text",
                ),
                make_issue_row(
                    repository_id,
                    "example/widgets",
                    4,
                    body_recovery="unavailable",
                    body=None,
                ),
            ]
        )
    repository = SqlIssueRepository(clean_db)
    for number, expected in ((1, False), (2, True), (3, True), (4, True)):
        detail = repository.get("example/widgets", number)
        assert detail is not None
        assert detail.body_truncated is expected
