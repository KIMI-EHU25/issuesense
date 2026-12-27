from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from issuesense import cli
from issuesense.cli import format_ingest_result
from issuesense.config import Settings
from issuesense.db import make_engine
from issuesense.errors import (
    ConfigurationError,
    IngestFailedError,
    IngestPausedError,
    InvalidCursorError,
    IssueSenseError,
    RetryLimitError,
)
from issuesense.evaluation.dataset import (
    build_dataset,
    ensure_dataset_fingerprints,
    write_dataset,
)
from issuesense.github.client import _decode_envelope
from issuesense.github.models import (
    FetchProblem,
    IssueData,
    IssueIdentifierPage,
    IssuePage,
    NodeLookup,
    RepositoryOverview,
)
from issuesense.history import issue_content_digest
from issuesense.ingest import IngestService
from issuesense.models import (
    DuplicateLink,
    Issue,
    IssueTextVersion,
    Repository,
    SyncRun,
)
from issuesense.status import collect_status, format_status
from issuesense.verify import verify_repository
from tests.factories import (
    T0,
    T1,
    T2,
    T4,
    make_edit,
    make_issue,
    make_rename,
    make_target,
)
from tests.stub_source import StubSource


def _settings() -> Settings:
    return Settings(
        database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused",
        test_database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused_test",
        allowed_repositories=("owner/repo", "owner/other", "astral-sh/uv"),
        incremental_overlap_seconds=300,
    )


def _issues(count: int = 5) -> list[IssueData]:
    return [
        make_issue(
            node_id=f"I_issue{number}",
            number=number,
            title=f"Example issue {number}",
            body=f"Example body {number}",
            url=f"https://example.test/owner/repo/issues/{number}",
        )
        for number in range(1, count + 1)
    ]


def _service(
    engine: Engine,
    source: StubSource,
    *,
    page_size: int = 25,
    now: datetime = T4,
) -> IngestService:
    return IngestService(
        engine,
        source,
        _settings(),
        page_size=page_size,
        now=lambda: now,
    )


def _latest_run(engine: Engine) -> SyncRun:
    with Session(engine) as session:
        run = session.scalar(select(SyncRun).order_by(SyncRun.id.desc()).limit(1))
    assert run is not None
    return run


def _snapshot(engine: Engine, *, include_run: bool = True) -> dict[str, object]:
    with Session(engine) as session:
        issues = [
            (
                row.node_id,
                row.number,
                row.title,
                row.body,
                row.state,
                row.state_reason,
                tuple(row.labels),
                row.created_at,
                row.updated_at,
                row.closed_at,
                row.last_edited_at,
                row.url,
                row.title_recovery,
                row.body_recovery,
                row.content_digest,
                row.upstream_status,
                row.details_complete,
                row.last_seen_at,
            )
            for row in session.scalars(select(Issue).order_by(Issue.node_id)).all()
        ]
        versions = [
            (
                issue_node,
                version.field,
                version.valid_from,
                version.text,
                version.source,
                version.upstream_event_id,
                version.is_gap,
                version.version_key,
                version.sequence,
            )
            for issue_node, version in session.execute(
                select(Issue.node_id, IssueTextVersion)
                .join(IssueTextVersion, IssueTextVersion.issue_id == Issue.id)
                .order_by(
                    Issue.node_id,
                    IssueTextVersion.field,
                    IssueTextVersion.sequence,
                    IssueTextVersion.version_key,
                )
            ).all()
        ]
        links = [
            (
                issue_node,
                link.record_key,
                link.canonical_node_id,
                link.canonical_number,
                link.canonical_repository,
                link.canonical_created_at,
                link.target_kind,
                link.target_typename,
                link.source,
                link.evidence_event_id,
                link.marked_at,
                link.removed_at,
                link.removed_event_id,
                link.is_current,
                link.marker_role,
            )
            for issue_node, link in session.execute(
                select(Issue.node_id, DuplicateLink)
                .join(DuplicateLink, DuplicateLink.duplicate_issue_id == Issue.id)
                .order_by(Issue.node_id, DuplicateLink.record_key)
            ).all()
        ]
        repository = session.scalar(select(Repository))
        snapshot: dict[str, object] = {
            "issues": issues,
            "versions": versions,
            "links": links,
            "watermark": repository.last_successful_watermark if repository else None,
        }
        if include_run:
            run = session.scalar(select(SyncRun).order_by(SyncRun.id.desc()).limit(1))
            if run is not None:
                snapshot["run"] = (
                    run.mode,
                    run.status,
                    run.cursor,
                    run.paging_complete,
                    run.inserted_count,
                    run.updated_count,
                    run.unchanged_count,
                    run.upstream_total_start,
                    run.upstream_total_end,
                    run.started_at,
                    run.finished_at,
                    run.error_list,
                )
        return snapshot


def _truncate(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE TABLE duplicate_link, issue_text_version, issue, "
                "sync_run, repository RESTART IDENTITY CASCADE"
            )
        )


class _MidRunOutageSource(StubSource):
    def __init__(self, issues: list[IssueData], *, outage_after_pages: int) -> None:
        super().__init__(issues)
        self.outage_active = True
        self.outage_after_pages = outage_after_pages
        self.page_successes = 0

    def _outage_started(self) -> bool:
        return self.outage_active and self.page_successes >= self.outage_after_pages

    def fetch_issue_page(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssuePage:
        if self._outage_started():
            raise RetryLimitError("simulated network outage")
        page = super().fetch_issue_page(
            owner,
            name,
            cursor=cursor,
            since=since,
            page_size=page_size,
        )
        self.page_successes += 1
        return page

    def fetch_issue_identifiers(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssueIdentifierPage:
        if self._outage_started():
            raise RetryLimitError("simulated network outage")
        return super().fetch_issue_identifiers(
            owner,
            name,
            cursor=cursor,
            since=since,
            page_size=page_size,
        )


class _OverviewOutageSource(StubSource):
    def __init__(self, issues: list[IssueData]) -> None:
        super().__init__(issues)
        self.fail_overview_calls: set[int] = set()
        self.overview_attempts = 0

    def repository_overview(
        self,
        owner: str,
        name: str,
        *,
        since: datetime | None = None,
    ) -> RepositoryOverview:
        self.overview_attempts += 1
        if self.overview_attempts in self.fail_overview_calls:
            raise RetryLimitError("simulated overview outage")
        return super().repository_overview(owner, name, since=since)


class _ShortPageOutageSource(StubSource):
    def __init__(self, issues: list[IssueData]) -> None:
        super().__init__(issues)
        self.outage_finished = False
        self.failure_count = 0

    def fetch_issue_page(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssuePage:
        if not self.outage_finished:
            self.failure_count += 1
            if page_size == 1:
                self.outage_finished = True
            raise RetryLimitError("simulated short network outage")
        return super().fetch_issue_page(
            owner,
            name,
            cursor=cursor,
            since=since,
            page_size=page_size,
        )


class _OutageAfterIdentifierSource(StubSource):
    def __init__(self, issues: list[IssueData]) -> None:
        super().__init__(issues)
        self.first_identifier_returned = False
        self.outage_active = False
        self.page_successes = 0
        self.identifier_attempts = 0

    def fetch_issue_page(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssuePage:
        if self.outage_active:
            raise RetryLimitError("simulated ongoing outage")
        if self.page_successes >= 1 and not self.first_identifier_returned:
            raise RetryLimitError("simulated outage before first identifier query")
        page = super().fetch_issue_page(
            owner,
            name,
            cursor=cursor,
            since=since,
            page_size=page_size,
        )
        self.page_successes += 1
        return page

    def fetch_issue_identifiers(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssueIdentifierPage:
        self.identifier_attempts += 1
        if self.outage_active:
            raise RetryLimitError("simulated ongoing outage")
        identifiers = super().fetch_issue_identifiers(
            owner,
            name,
            cursor=cursor,
            since=since,
            page_size=page_size,
        )
        if not self.first_identifier_returned:
            self.first_identifier_returned = True
            self.outage_active = True
        return identifiers


def test_full_ingest_handles_several_pages_and_last_page(clean_db: Engine) -> None:
    issues = _issues(5)
    source = StubSource(issues)
    result = _service(clean_db, source, page_size=2).ingest("owner/repo", full=True)
    assert result.status == "completed"
    assert (result.inserted, result.updated, result.unchanged) == (5, 0, 0)
    assert (result.upstream_total_start, result.upstream_total_end) == (5, 5)
    assert result.watermark == T4
    assert len(source.page_calls) == 3
    with Session(clean_db) as session:
        rows = session.scalars(select(Issue).order_by(Issue.number)).all()
        assert [row.node_id for row in rows] == [issue.node_id for issue in issues]
        assert rows[0].content_digest == issue_content_digest(issues[0])
        assert rows[0].title_recovery == "unchanged"
        run = _latest_run(clean_db)
        assert run.cursor == "cursor:5"
        assert run.paging_complete is True
        assert run.upstream_total_start == 5
        assert run.upstream_total_end == 5
        assert run.started_at == T4
        assert run.finished_at == T4


def test_two_repositories_with_the_same_issue_numbers_do_not_mix(clean_db: Engine) -> None:
    first_source = StubSource(_issues(3), repo_name="owner/repo", repo_node_id="R_repo")
    second_issues = [
        replace(
            issue,
            node_id=f"I_other{issue.number}",
            url=f"https://example.test/owner/other/issues/{issue.number}",
        )
        for issue in _issues(2)
    ]
    second_source = StubSource(second_issues, repo_name="owner/other", repo_node_id="R_other")
    first_result = _service(clean_db, first_source, page_size=2).ingest("owner/repo", full=True)
    second_result = _service(clean_db, second_source, page_size=2).ingest("owner/other", full=True)
    assert first_result.inserted == 3
    assert second_result.inserted == 2

    with Session(clean_db) as session:
        repositories = session.scalars(select(Repository).order_by(Repository.name)).all()
        assert [(repo.owner, repo.name) for repo in repositories] == [
            ("owner", "other"),
            ("owner", "repo"),
        ]
        per_repository = {
            repo.name: session.scalars(
                select(Issue.number).where(Issue.repository_id == repo.id).order_by(Issue.number)
            ).all()
            for repo in repositories
        }
        assert per_repository == {"other": [1, 2], "repo": [1, 2, 3]}
        assert session.scalar(select(func.count(Issue.id))) == 5
        assert session.scalar(select(func.count(IssueTextVersion.id))) == 10

    statuses = collect_status(clean_db)
    assert [(status.slug, status.issue_count) for status in statuses] == [
        ("owner/other", 2),
        ("owner/repo", 3),
    ]

    verification = verify_repository(clean_db, second_source, "owner/other")
    assert verification.random_numbers == (1, 2)
    assert verification.checked == 2
    assert verification.mismatches == ()


def test_evaluation_dataset_fingerprint_rejects_changed_database(
    clean_db: Engine,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _service(clean_db, StubSource(_issues(2)), page_size=2).ingest("owner/repo", full=True)
    dataset = build_dataset(clean_db, extracted_at=T4)
    assert dataset.repositories["owner/repo"].issue_count == 2
    ensure_dataset_fingerprints(clean_db, dataset)

    with Session(clean_db) as session:
        issue = session.scalar(select(Issue).where(Issue.number == 1))
        assert issue is not None
        issue.title = "changed title"
        session.commit()

    with pytest.raises(IssueSenseError, match="fingerprint mismatch"):
        ensure_dataset_fingerprints(clean_db, dataset)

    dataset_path = tmp_path / "changed-database.json"
    write_dataset(dataset, dataset_path)
    monkeypatch.setenv("ISSUESENSE_DATABASE_URL", test_settings.test_database_url)
    monkeypatch.setenv("ISSUESENSE_TEST_DATABASE_URL", test_settings.test_database_url)
    monkeypatch.setenv("ISSUESENSE_EVAL_DATABASE_URL", test_settings.test_database_url)
    code = cli.main(
        [
            "evaluate",
            "--dataset",
            str(dataset_path),
            "--output-dir",
            str(tmp_path / "results"),
        ]
    )
    assert code == 1
    assert "fingerprint mismatch" in capsys.readouterr().err
    assert not (tmp_path / "results" / "results.json").exists()


def test_full_ingest_of_empty_repository_completes(clean_db: Engine) -> None:
    result = _service(clean_db, StubSource([]), page_size=2).ingest("owner/repo", full=True)
    assert result.status == "completed"
    assert result.inserted == 0
    assert result.upstream_total_start == 0
    assert result.watermark == T4
    run = _latest_run(clean_db)
    assert run.cursor is None
    assert run.paging_complete is True


@pytest.mark.parametrize("failure_kind", ["graphql", "retry"])
def test_page_level_errors_shrink_and_eventually_complete(
    clean_db: Engine,
    failure_kind: str,
) -> None:
    issues = _issues(4)
    source = StubSource(issues)
    if failure_kind == "graphql":
        source.graphql_fail_page_sizes = {4, 2}
    else:
        source.retry_fail_page_sizes = {4, 2}
    result = _service(clean_db, source, page_size=4).ingest("owner/repo", full=True)
    assert result.status == "completed"
    assert result.inserted == 4
    assert result.error_count == 0
    assert result.watermark == T4
    assert [call.page_size for call in source.page_calls[:3]] == [4, 2, 1]
    with Session(clean_db) as session:
        assert session.scalar(select(func.count(Issue.id))) == 4


@pytest.mark.parametrize(
    ("failure_field", "expected_error"),
    [
        ("graphql_fail_numbers", "GRAPHQL_ERROR"),
        ("retry_fail_numbers", "retry_exhausted"),
    ],
)
def test_one_persistently_failing_issue_is_recorded_and_run_continues(
    clean_db: Engine,
    failure_field: str,
    expected_error: str,
) -> None:
    source = StubSource(_issues(3))
    setattr(source, failure_field, {2})
    result = _service(clean_db, source, page_size=2).ingest("owner/repo", full=True)
    assert result.status == "completed_with_errors"
    assert result.inserted == 2
    assert result.watermark is None
    assert result.error_count == 1
    run = _latest_run(clean_db)
    assert run.error_list == [{"issue_number": 2, "error_type": expected_error}]
    assert [call.page_size for call in source.page_calls if call.cursor == "cursor:1"] == [2, 1, 1]
    with Session(clean_db) as session:
        assert list(session.scalars(select(Issue.number).order_by(Issue.number)).all()) == [1, 3]


def test_short_outage_after_size_one_exhaustion_does_not_record_an_issue(
    clean_db: Engine,
) -> None:
    source = _ShortPageOutageSource(_issues(4))
    result = _service(clean_db, source, page_size=4).ingest("owner/repo", full=True)
    assert source.failure_count == 3
    assert result.status == "completed"
    assert result.inserted == 4
    assert result.error_count == 0
    assert result.watermark == T4
    assert _latest_run(clean_db).error_list == []


def test_failed_issue_number_and_error_type_are_visible_without_issue_text(
    clean_db: Engine,
) -> None:
    source = StubSource(_issues(3))
    source.graphql_fail_numbers = {2}
    result = _service(clean_db, source, page_size=2).ingest("owner/repo", full=True)

    assert result.errors == ((2, "GRAPHQL_ERROR"),)
    ingest_output = format_ingest_result(result)
    status_output = format_status(collect_status(clean_db))
    assert "failed_issues=2:GRAPHQL_ERROR" in ingest_output
    assert "latest_run_errors=2:GRAPHQL_ERROR" in status_output
    assert "Example issue" not in ingest_output
    assert "Example body" not in ingest_output
    assert "Example issue" not in status_output
    assert "Example body" not in status_output


def test_outage_after_first_identifier_query_pauses_without_recording(
    clean_db: Engine,
) -> None:
    source = _OutageAfterIdentifierSource(_issues(5))
    service = _service(clean_db, source, page_size=2)
    with pytest.raises(IngestPausedError):
        service.ingest("owner/repo", full=True)

    paused_run = _latest_run(clean_db)
    assert paused_run.status == "running"
    assert paused_run.cursor == "cursor:2"
    assert paused_run.inserted_count == 2
    assert paused_run.error_list == []
    assert source.identifier_attempts == 2
    with Session(clean_db) as session:
        assert list(session.scalars(select(Issue.number).order_by(Issue.number)).all()) == [
            1,
            2,
        ]

    source.outage_active = False
    result = service.ingest("owner/repo", full=True)
    assert result.status == "completed"
    assert result.resumed is True
    assert result.inserted == 5
    assert source.identifier_attempts == 2


def test_network_outage_keeps_run_resumable_and_matches_uninterrupted(
    clean_db: Engine,
) -> None:
    issues = _issues(5)
    source = _MidRunOutageSource(issues, outage_after_pages=1)
    service = _service(clean_db, source, page_size=2)
    with pytest.raises(IngestPausedError) as caught:
        service.ingest("owner/repo", full=True)
    assert "run the same ingest command again" in str(caught.value)

    paused_run = _latest_run(clean_db)
    paused_run_id = paused_run.id
    assert paused_run.status == "running"
    assert paused_run.cursor == "cursor:2"
    assert paused_run.inserted_count == 2
    assert paused_run.error_list == []
    assert _snapshot(clean_db)["watermark"] is None

    source.outage_active = False
    resumed = service.ingest("owner/repo", full=True)
    assert resumed.status == "completed"
    assert resumed.resumed is True
    assert resumed.inserted == 5
    assert _latest_run(clean_db).id == paused_run_id
    resumed_snapshot = _snapshot(clean_db)

    _truncate(clean_db)
    uninterrupted = _service(clean_db, StubSource(issues), page_size=2).ingest(
        "owner/repo", full=True
    )
    assert uninterrupted.status == "completed"
    assert resumed_snapshot == _snapshot(clean_db)


def test_overview_retry_exhaustion_keeps_run_running_including_rerun(
    clean_db: Engine,
) -> None:
    source = _OverviewOutageSource(_issues(2))
    source.fail_overview_calls = {2}
    service = _service(clean_db, source, page_size=2)
    with pytest.raises(IngestPausedError):
        service.ingest("owner/repo", full=True)

    run = _latest_run(clean_db)
    assert run.status == "running"
    assert run.paging_complete is True
    assert run.cursor == "cursor:2"
    assert run.inserted_count == 2
    assert run.error_list == []
    assert len(source.page_calls) == 1

    source.fail_overview_calls.add(3)
    with pytest.raises(IngestPausedError):
        service.ingest("owner/repo", full=True)
    with Session(clean_db) as session:
        assert session.scalar(select(func.count(SyncRun.id))) == 1
    assert _latest_run(clean_db).status == "running"

    source.fail_overview_calls.clear()
    result = service.ingest("owner/repo", full=True)
    assert result.status == "completed"
    assert result.resumed is True
    assert len(source.page_calls) == 1
    assert _latest_run(clean_db).status == "completed"


def test_issue_with_nested_fetch_problem_is_stored_as_incomplete_without_watermark(
    clean_db: Engine,
) -> None:
    issue = make_issue(
        node_id="I_issue1",
        number=1,
        edits_complete=False,
        timeline_complete=False,
        fetch_problems=(FetchProblem(issue_number=1, error_type="GRAPHQL_ERROR"),),
    )
    result = _service(clean_db, StubSource([issue])).ingest("owner/repo", full=True)
    assert result.status == "completed_with_errors"
    assert result.watermark is None
    with Session(clean_db) as session:
        row = session.scalar(select(Issue).where(Issue.node_id == "I_issue1"))
        assert row is not None
        assert row.details_complete is False
        assert row.body_recovery == "unavailable"
        assert row.title_recovery == "unavailable"


def test_invalid_cursor_restarts_full_run_from_the_beginning(clean_db: Engine) -> None:
    source = StubSource(_issues(4))
    source.invalid_cursor_on_calls = {2}
    result = _service(clean_db, source, page_size=2).ingest("owner/repo", full=True)
    assert result.status == "completed"
    assert result.inserted == 2
    assert result.unchanged == 2
    with Session(clean_db) as session:
        runs = session.scalars(select(SyncRun).order_by(SyncRun.id)).all()
        assert [run.status for run in runs] == ["failed", "completed"]
        assert runs[0].error_list == [{"issue_number": None, "error_type": "invalid_cursor"}]
        assert runs[1].cursor == "cursor:4"
        assert len(session.scalars(select(Issue)).all()) == 4


def test_an_import_that_must_not_restart_stops_at_an_invalid_cursor(clean_db: Engine) -> None:
    source = StubSource(_issues(4))
    source.invalid_cursor_on_calls = {2}
    service = IngestService(
        clean_db, source, _settings(), page_size=2, restart_on_invalid_cursor=False
    )
    with pytest.raises(InvalidCursorError):
        service.ingest("owner/repo", full=True)
    with Session(clean_db) as session:
        assert [run.status for run in session.scalars(select(SyncRun)).all()] == ["failed"]
    assert len(source.page_calls) == 2


def test_a_pause_names_the_run_it_belongs_to(clean_db: Engine) -> None:
    source = _OverviewOutageSource(_issues(2))
    source.fail_overview_calls = {1, 3}
    service = _service(clean_db, source, page_size=2)
    for expected in (None, 1):
        with pytest.raises(IngestPausedError) as caught:
            service.ingest("owner/repo", full=True)
        assert caught.value.run_id == expected


def test_invalid_cursor_during_incremental_restarts_from_last_watermark(
    clean_db: Engine,
) -> None:
    later = T4 + timedelta(hours=1)
    baseline = [
        make_issue(
            node_id=issue.node_id,
            number=issue.number,
            title=issue.title,
            body=issue.body,
            url=issue.url,
            updated_at=later,
        )
        for issue in _issues(2)
    ]
    baseline_result = _service(clean_db, StubSource(baseline)).ingest("owner/repo", full=True)
    assert baseline_result.status == "completed"
    source = StubSource(baseline)
    source.invalid_cursor_on_calls = {1}
    result = _service(clean_db, source, page_size=1).ingest("owner/repo")
    assert result.status == "completed"
    assert result.mode == "incremental"
    expected_since = T4 - timedelta(seconds=300)
    with Session(clean_db) as session:
        runs = session.scalars(
            select(SyncRun).where(SyncRun.mode == "incremental").order_by(SyncRun.id)
        ).all()
    assert [run.status for run in runs] == ["failed", "completed"]
    assert [run.since_at for run in runs] == [expected_since, expected_since]


def test_incremental_requires_a_successful_baseline(clean_db: Engine) -> None:
    with pytest.raises(ConfigurationError):
        _service(clean_db, StubSource(_issues(1))).ingest("owner/repo")
    with Session(clean_db) as session:
        assert session.scalar(select(SyncRun)) is None


def test_rollback_when_an_issue_write_fails_mid_page(clean_db: Engine) -> None:
    _install_failure_trigger(
        clean_db,
        name="tests_fail_issue_write",
        table="issue",
        body=(
            "IF TG_OP = 'INSERT' AND NEW.number = 2 THEN "
            "RAISE EXCEPTION 'forced mid-page failure'; END IF; RETURN NEW;"
        ),
    )
    try:
        with pytest.raises(IngestFailedError):
            _service(clean_db, StubSource(_issues(2)), page_size=2).ingest("owner/repo", full=True)
        with Session(clean_db) as session:
            assert session.scalar(select(func.count(Issue.id))) == 0
            run = _latest_run(clean_db)
            assert run.status == "failed"
            assert run.cursor is None
            assert run.inserted_count == 0
            assert session.scalar(select(Repository.last_successful_watermark)) is None
            assert session.scalar(select(func.count(IssueTextVersion.id))) == 0
            assert session.scalar(select(func.count(DuplicateLink.id))) == 0
    finally:
        _drop_failure_trigger(clean_db, "tests_fail_issue_write", "issue")


def test_rollback_when_saving_the_cursor_fails(clean_db: Engine) -> None:
    _install_failure_trigger(
        clean_db,
        name="tests_fail_cursor_update",
        table="sync_run",
        body=(
            "IF NEW.cursor IS DISTINCT FROM OLD.cursor THEN "
            "RAISE EXCEPTION 'forced cursor save failure'; END IF; RETURN NEW;"
        ),
        timing="BEFORE UPDATE",
    )
    try:
        with pytest.raises(IngestFailedError):
            _service(clean_db, StubSource(_issues(2)), page_size=2).ingest("owner/repo", full=True)
        with Session(clean_db) as session:
            assert session.scalar(select(func.count(Issue.id))) == 0
            run = _latest_run(clean_db)
            assert run.status == "failed"
            assert run.cursor is None
            assert run.inserted_count == 0
            assert session.scalar(select(Repository.last_successful_watermark)) is None
    finally:
        _drop_failure_trigger(clean_db, "tests_fail_cursor_update", "sync_run")


def test_interrupted_then_resumed_run_equals_uninterrupted_run(clean_db: Engine) -> None:
    issues = _issues(5)
    source = StubSource(issues)
    source.interrupt_on_call = 2
    service = _service(clean_db, source, page_size=2)
    with pytest.raises(KeyboardInterrupt):
        service.ingest("owner/repo", full=True)
    interrupted_run = _latest_run(clean_db)
    assert interrupted_run.status == "running"
    assert interrupted_run.cursor == "cursor:2"
    assert interrupted_run.inserted_count == 2
    assert _snapshot(clean_db)["watermark"] is None

    resumed = service.ingest("owner/repo", full=True)
    assert resumed.status == "completed"
    assert resumed.inserted == 5
    interrupted_snapshot = _snapshot(clean_db)

    _truncate(clean_db)
    uninterrupted = _service(clean_db, StubSource(issues), page_size=2).ingest(
        "owner/repo", full=True
    )
    assert uninterrupted.status == "completed"
    uninterrupted_snapshot = _snapshot(clean_db)
    assert interrupted_snapshot == uninterrupted_snapshot


def test_same_data_twice_produces_no_content_changes(clean_db: Engine) -> None:
    target = make_target(1, node_id="I_issue1", created_at=T0)
    issues = [
        make_issue(
            node_id="I_issue2",
            number=2,
            title="Example renamed title",
            body="Second body",
            edits=(
                make_edit("E0", T0, "First body"),
                make_edit("E1", T1, "Second body"),
            ),
            timeline=(make_rename("R1", T1, "First title", "Example renamed title"),),
            duplicate_of=target,
        ),
        *_issues(2)[:1],
    ]
    source = StubSource(issues)
    service = _service(clean_db, source, page_size=2)
    first = service.ingest("owner/repo", full=True)
    assert first.status == "completed"
    before = _snapshot(clean_db, include_run=False)
    second = service.ingest("owner/repo", full=True)
    assert second.status == "completed"
    assert second.inserted == 0
    assert second.updated == 0
    assert second.unchanged == 2
    assert _snapshot(clean_db, include_run=False) == before


def test_sliding_100_edit_cap_removes_a_dropped_stale_version(
    clean_db: Engine,
) -> None:
    original_edits = tuple(
        make_edit(f"E{i}", T0 + timedelta(minutes=i), f"version {i}") for i in range(100)
    )
    issue = make_issue(
        node_id="I_cap",
        number=1000,
        body="version 99",
        edits=original_edits,
        edits_total_count=100,
    )
    source = StubSource([issue])
    service = _service(clean_db, source, page_size=100)
    first = service.ingest("owner/repo", full=True)
    assert first.status == "completed"

    replacement = make_edit("E100", T0 + timedelta(minutes=100), "version 100")
    capped = replace(
        issue,
        body="version 100",
        edits=(original_edits[0], *original_edits[2:], replacement),
        edits_total_count=100,
        updated_at=T4,
    )
    source.issues = [capped]
    second = service.ingest("owner/repo")
    assert second.status == "completed"
    assert second.updated == 1

    with Session(clean_db) as session:
        row = session.scalar(select(Issue).where(Issue.node_id == "I_cap"))
        assert row is not None
        assert row.body_recovery == "incomplete"
        body_keys = list(
            session.scalars(
                select(IssueTextVersion.version_key).where(
                    IssueTextVersion.issue_id == row.id,
                    IssueTextVersion.field == "body",
                )
            ).all()
        )
    assert len(body_keys) == 100
    assert "edit:E1" not in body_keys
    assert "edit:E100" in body_keys
    verification = verify_repository(clean_db, source, "owner/repo")
    assert verification.mismatches == ()


def test_same_updated_at_across_page_boundaries_is_not_skipped(clean_db: Engine) -> None:
    issues = [issue for issue in _issues(3)]
    issues = [
        make_issue(
            node_id=issue.node_id,
            number=issue.number,
            title=issue.title,
            body=issue.body,
            url=issue.url,
            updated_at=T4,
        )
        for issue in issues
    ]
    source = StubSource(issues)
    service = _service(clean_db, source, page_size=1)
    assert service.ingest("owner/repo", full=True).inserted == 3
    result = service.ingest("owner/repo")
    assert result.status == "completed"
    assert result.unchanged == 3
    incremental_calls = source.page_calls[3:]
    assert [call.page_size for call in incremental_calls] == [1, 1, 1]
    assert all(call.since == T4 - timedelta(seconds=300) for call in incremental_calls)


def test_missing_issued_are_looked_up_and_classified(clean_db: Engine) -> None:
    issues = _issues(3)
    source = StubSource(issues)
    current = [T4]

    def now() -> datetime:
        return current[0]

    service = IngestService(
        clean_db,
        source,
        _settings(),
        page_size=2,
        now=now,
    )
    assert service.ingest("owner/repo", full=True).status == "completed"
    source.issues = []
    source.lookups = {
        "I_issue1": NodeLookup(kind="issue", repository_name="owner/repo"),
        "I_issue2": NodeLookup(kind="issue", repository_name="another/repo"),
        "I_issue3": NodeLookup(kind="missing", repository_name=None),
    }
    current[0] = T4 + timedelta(hours=1)
    result = service.ingest("owner/repo", full=True)
    assert result.status == "completed"
    with Session(clean_db) as session:
        statuses = dict(session.execute(select(Issue.number, Issue.upstream_status)).all())
    assert statuses == {1: "present", 2: "transferred", 3: "not_accessible"}
    assert set(source.lookup_calls) == {"I_issue1", "I_issue2", "I_issue3"}


def test_watermark_is_run_start_not_completion_time(clean_db: Engine) -> None:
    times = iter([T0, T1, T2, T4, T4, T4])

    class Clock:
        def __call__(self) -> datetime:
            return next(times, T4)

    service = IngestService(
        clean_db,
        StubSource(_issues(1)),
        _settings(),
        page_size=1,
        now=Clock(),
    )
    result = service.ingest("owner/repo", full=True)
    run = _latest_run(clean_db)
    assert result.watermark == run.started_at
    assert run.finished_at is not None
    assert run.started_at < run.finished_at


def _install_failure_trigger(
    engine: Engine,
    *,
    name: str,
    table: str,
    body: str,
    timing: str = "BEFORE INSERT",
) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                f"CREATE OR REPLACE FUNCTION {name}_fn() RETURNS trigger "
                f"LANGUAGE plpgsql AS $$ BEGIN {body} END; $$"
            )
        )
        connection.execute(
            text(
                f"CREATE TRIGGER {name} {timing} ON {table} "
                f"FOR EACH ROW EXECUTE FUNCTION {name}_fn()"
            )
        )


def _drop_failure_trigger(engine: Engine, name: str, table: str) -> None:
    with engine.begin() as connection:
        connection.execute(text(f"DROP TRIGGER IF EXISTS {name} ON {table}"))
        connection.execute(text(f"DROP FUNCTION IF EXISTS {name}_fn()"))


def test_an_issue_with_characters_that_cannot_be_stored_does_not_stop_the_import(
    clean_db: Engine,
) -> None:
    raw = json.dumps({"title": "bad \x00 title", "body": "half \ud800 pair \x00"}).encode()
    decoded = _decode_envelope(raw)
    assert decoded is not None
    issues = _issues(3)
    issues[1] = replace(issues[1], title=decoded["title"], body=decoded["body"])
    result = _service(clean_db, StubSource(issues), page_size=2).ingest("owner/repo", full=True)
    assert (result.status, result.inserted, result.error_count) == ("completed", 3, 0)
    with Session(clean_db) as session:
        row = session.scalars(select(Issue).where(Issue.number == issues[1].number)).one()
        assert row.title == "bad \ufffd title"
        assert row.body == "half \ufffd pair \ufffd"


def test_a_database_error_does_not_print_issue_texts(clean_db: Engine) -> None:
    engine = make_engine(clean_db.url.render_as_string(hide_password=False))
    try:
        with engine.connect() as connection, pytest.raises(SQLAlchemyError) as caught:
            connection.execute(text("SELECT CAST(:value AS integer)"), {"value": "SECRET ISSUE"})
    finally:
        engine.dispose()
    assert "parameters hidden" in str(caught.value)
    assert "[parameters:" not in str(caught.value)
