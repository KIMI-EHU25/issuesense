from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.config import Settings
from issuesense.contracts import ResolutionLabel
from issuesense.errors import AuthenticationError, GraphQLResponseError, RetryLimitError
from issuesense.evidence import __main__ as evidence_command
from issuesense.evidence import rules
from issuesense.evidence.fetch import EvidenceFetchService
from issuesense.evidence.provider import StoredEvidenceProvider
from issuesense.github.evidence_models import (
    Page,
    PageInfo,
    RawChangedFile,
    RawComment,
    RawIssue,
    RawPullRequest,
    RawTimelineEvent,
)
from issuesense.github.evidence_queries import (
    EVIDENCE_CLOSING_PAGE_QUERY,
    EVIDENCE_COMMENT_PAGE_QUERY,
    EVIDENCE_COMMIT_PRS_PAGE_QUERY,
    EVIDENCE_COMMIT_PRS_QUERY,
    EVIDENCE_ISSUE_BATCH_QUERY,
    EVIDENCE_PR_FILES_PAGE_QUERY,
    EVIDENCE_PR_FILES_QUERY,
    EVIDENCE_TIMELINE_PAGE_QUERY,
    EVIDENCE_XREF_PAGE_QUERY,
)
from issuesense.github.evidence_source import _parse_comment
from issuesense.models import (
    ChangedFile,
    Issue,
    IssueComment,
    IssueEvidenceState,
    IssuePullRequestLink,
    PullRequest,
)
from tests.factories import T0, T1, T2, T4
from tests.test_evidence_support import (
    node_for,
    reset_evidence_tables,
    seed_comment,
    seed_issue,
    seed_link,
    seed_pull_request,
    seed_repository,
    seed_state,
)


@pytest.fixture
def evidence_db(clean_db: Engine) -> Engine:
    reset_evidence_tables(clean_db)
    return clean_db


@pytest.fixture(autouse=True)
def _pre_switch_comment_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rules, "DISABLED_COMMENT_KINDS", frozenset())


def _page(
    nodes: tuple[Any, ...] = (),
    *,
    next_cursor: str | None = None,
    total: int | None = None,
) -> Page[Any]:
    return Page(
        nodes=nodes,
        page_info=PageInfo(has_next_page=next_cursor is not None, end_cursor=next_cursor),
        total_count=len(nodes) if total is None else total,
    )


def _comment(
    node_id: str = "C_1",
    body: str = "This happens because of the resolver.",
    *,
    association: str = "MEMBER",
    kind: str = "user",
    is_minimized: bool = False,
    created_at: datetime = T1,
) -> RawComment:
    return RawComment(
        node_id=node_id,
        url=f"https://github.com/astral-sh/uv/issues/1#issuecomment-{node_id}",
        body=body,
        author_association=association,
        author_kind=kind,
        is_issue_author=False,
        is_minimized=is_minimized,
        minimized_reason="outdated" if is_minimized else None,
        created_at=created_at,
        last_edited_at=None,
    )


def _pr(
    node_id: str = "PR_1",
    number: int = 10,
    *,
    repository: str = "astral-sh/uv",
    state: str = "MERGED",
    merged_at: datetime | None = T2,
) -> RawPullRequest:
    return RawPullRequest(
        node_id=node_id,
        repository=repository,
        number=number,
        title="Example pull request",
        state=state,
        url=f"https://github.com/{repository}/pull/{number}",
        created_at=T0,
        closed_at=merged_at,
        merged_at=merged_at,
    )


def _closed_event(
    node_id: str = "CE_1",
    *,
    pull_request: RawPullRequest | None = None,
    commit_id: str | None = None,
    created_at: datetime = T2,
) -> RawTimelineEvent:
    return RawTimelineEvent(
        node_id=node_id,
        kind="closed",
        created_at=created_at,
        state_reason="COMPLETED",
        closing_pr=pull_request,
        closing_commit_id=commit_id,
    )


def _raw_issue(
    number: int,
    *,
    state: str = "OPEN",
    state_reason: str | None = None,
    comments: Page[Any] | None = None,
    closing: Page[Any] | None = None,
    closing_auto: Page[Any] | None = None,
    timeline: Page[Any] | None = None,
    cross_references: Page[Any] | None = None,
    updated_at: datetime = T4,
) -> RawIssue:
    return RawIssue(
        node_id=node_for(number),
        number=number,
        url=f"https://github.com/astral-sh/uv/issues/{number}",
        state=state,
        state_reason=state_reason,
        updated_at=updated_at,
        comments=comments or _page(()),
        closing=closing or _page(()),
        closing_auto=closing_auto or _page(()),
        timeline=timeline or _page(()),
        cross_references=cross_references or _page(()),
    )


class FakeEvidenceSource:
    def __init__(self, issues: list[RawIssue]) -> None:
        self.issues = {issue.node_id: issue for issue in issues}
        self.fetch_calls: list[list[str]] = []
        self.batch_failures: set[str] = set()
        self.interrupt_on_call: int | None = None
        self.comment_pages: dict[tuple[str, str], Page[Any]] = {}
        self.closing_pages: dict[tuple[str, str, bool], Page[Any]] = {}
        self.timeline_pages: dict[tuple[str, str], Page[Any]] = {}
        self.cross_reference_pages: dict[tuple[str, str], Page[Any]] = {}
        self.commit_pages: dict[str, Page[Any]] = {}
        self.commit_follow_pages: dict[tuple[str, str], Page[Any]] = {}
        self.file_pages: dict[tuple[str, str | None], Page[Any]] = {}
        self.lookup: dict[tuple[str, int], RawPullRequest | None] = {}
        self.page_failures: dict[tuple[str, str, str], Exception] = {}
        self.page_error_signal: str | None = None

    def _maybe_fail_page(self, kind: str, identifier: str, cursor: str) -> None:
        failure = self.page_failures.get((kind, identifier, cursor))
        if failure is not None:
            raise failure

    def fetch_issue_page(self, issue_node_ids: Sequence[str]) -> Mapping[str, RawIssue]:
        self.fetch_calls.append(list(issue_node_ids))
        if self.interrupt_on_call is not None and len(self.fetch_calls) >= self.interrupt_on_call:
            self.interrupt_on_call = None
            raise RetryLimitError("GitHub request failed after network retries")
        if any(node_id in self.batch_failures for node_id in issue_node_ids):
            raise GraphQLResponseError(("NOT_FOUND",))
        return {
            node_id: self.issues[node_id] for node_id in issue_node_ids if node_id in self.issues
        }

    def fetch_comment_page(self, issue_node_id: str, cursor: str) -> Page[Any]:
        self._maybe_fail_page("comment", issue_node_id, cursor)
        return self.comment_pages.get((issue_node_id, cursor), _page(()))

    def fetch_closing_page(self, issue_node_id: str, cursor: str, *, automatic: bool) -> Page[Any]:
        self._maybe_fail_page("closing", issue_node_id, cursor)
        return self.closing_pages.get((issue_node_id, cursor, automatic), _page(()))

    def fetch_timeline_page(self, issue_node_id: str, cursor: str) -> Page[Any]:
        self._maybe_fail_page("timeline", issue_node_id, cursor)
        return self.timeline_pages.get((issue_node_id, cursor), _page(()))

    def fetch_cross_reference_page(self, issue_node_id: str, cursor: str) -> Page[Any]:
        self._maybe_fail_page("xref", issue_node_id, cursor)
        return self.cross_reference_pages.get((issue_node_id, cursor), _page(()))

    def fetch_commit_pull_requests(self, commit_node_ids: Sequence[str]) -> Mapping[str, Page[Any]]:
        return {
            commit_id: self.commit_pages.get(commit_id, _page(())) for commit_id in commit_node_ids
        }

    def fetch_commit_pull_requests_page(self, commit_node_id: str, cursor: str) -> Page[Any]:
        return self.commit_follow_pages.get((commit_node_id, cursor), _page(()))

    def fetch_pull_request_files(
        self, pull_request_node_ids: Sequence[str]
    ) -> Mapping[str, Page[Any]]:
        return {
            node_id: self.file_pages.get((node_id, None), _page(()))
            for node_id in pull_request_node_ids
        }

    def fetch_pull_request_files_page(self, pull_request_node_id: str, cursor: str) -> Page[Any]:
        return self.file_pages.get((pull_request_node_id, cursor), _page(()))

    def fetch_pull_requests_by_number(
        self, references: Sequence[tuple[str, int]]
    ) -> Mapping[tuple[str, int], RawPullRequest | None]:
        return {reference: self.lookup.get(reference) for reference in references}


def _service(
    engine: Engine,
    source: FakeEvidenceSource,
    *,
    batch_size: int = 25,
    now: datetime = T4,
) -> EvidenceFetchService:
    return EvidenceFetchService(
        engine,
        source,
        batch_size=batch_size,
        now=lambda: now,
    )


def _snapshot(engine: Engine) -> dict[str, list[tuple[Any, ...]]]:
    from issuesense.models import IssueEvidenceState as State

    with Session(engine) as session:
        return {
            "issue": [
                (row.id, row.node_id, row.updated_at, row.last_seen_at)
                for row in session.scalars(select(Issue).order_by(Issue.id))
            ],
            "state": [
                tuple(getattr(row, column.name) for column in State.__table__.columns)
                for row in session.scalars(select(State).order_by(State.issue_id))
            ],
            "comment": [
                tuple(row)
                for row in session.execute(
                    select(
                        IssueComment.id,
                        IssueComment.node_id,
                        IssueComment.body,
                        IssueComment.last_seen_at,
                    ).order_by(IssueComment.id)
                )
            ],
            "link": [
                tuple(row)
                for row in session.execute(
                    select(
                        IssuePullRequestLink.id,
                        IssuePullRequestLink.source,
                        IssuePullRequestLink.source_key,
                        IssuePullRequestLink.relation,
                        IssuePullRequestLink.last_seen_at,
                    ).order_by(IssuePullRequestLink.id)
                )
            ],
            "pull_request": [
                tuple(row)
                for row in session.execute(
                    select(
                        PullRequest.id,
                        PullRequest.node_id,
                        PullRequest.state,
                        PullRequest.last_seen_at,
                    ).order_by(PullRequest.id)
                )
            ],
            "file": [
                tuple(row)
                for row in session.execute(
                    select(
                        ChangedFile.id,
                        ChangedFile.pull_request_id,
                        ChangedFile.path,
                    ).order_by(ChangedFile.id)
                )
            ],
        }


def test_fetch_creates_complete_state_and_rows(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                comments=_page((_comment(),)),
                closing=_page((_pr(),)),
            )
        ]
    )
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.complete == 1
    assert result.incomplete == 0
    assert result.failed == 0
    with Session(evidence_db) as session:
        state = session.get(IssueEvidenceState, issue_id)
        assert state is not None
        assert state.status == "complete"
        assert state.comments_stored == 1
        assert state.comments_total == 1
        assert state.links_complete is True
        assert state.last_closed_at is None
        assert session.scalar(select(func.count()).select_from(IssueComment)) == 1
        assert session.scalar(select(func.count()).select_from(PullRequest)) == 1
        assert session.scalar(select(func.count()).select_from(IssuePullRequestLink)) == 1
        link = session.scalar(select(IssuePullRequestLink))
        assert link is not None
        assert link.source == "closing_reference"
        assert link.manually_linked is True


def test_fetch_paginates_comments_links_and_files(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    first_files = tuple(
        RawChangedFile(
            path=f"a/{index}.py",
            change_type="MODIFIED",
            additions=1,
            deletions=1,
        )
        for index in range(20)
    )
    more_files = tuple(
        RawChangedFile(
            path=f"b/{index}.py",
            change_type="ADDED",
            additions=2,
            deletions=0,
        )
        for index in range(5)
    )
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                state="CLOSED",
                state_reason="COMPLETED",
                comments=_page(
                    (_comment("C_1"),),
                    next_cursor="comment-page-2",
                    total=2,
                ),
                closing=_page(
                    (_pr("PR_1", 10),),
                    next_cursor="link-page-2",
                    total=2,
                ),
            )
        ]
    )
    source.comment_pages[("I_issue_1", "comment-page-2")] = _page(
        (_comment("C_2", "This is explained because it is intentional."),),
        total=2,
    )
    source.closing_pages[("I_issue_1", "link-page-2", False)] = _page(
        (_pr("PR_2", 11),),
        total=2,
    )
    source.file_pages[("PR_1", None)] = _page(first_files, next_cursor="file-page-2", total=25)
    source.file_pages[("PR_1", "file-page-2")] = _page(more_files, total=25)

    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.complete == 1
    with Session(evidence_db) as session:
        state = session.get(IssueEvidenceState, issue_id)
        assert state is not None
        assert state.status == "complete"
        assert state.comments_stored == 2
        assert state.comments_total == 2
        assert session.scalar(select(func.count()).select_from(IssueComment)) == 2
        assert session.scalar(select(func.count()).select_from(IssuePullRequestLink)) == 2
        assert session.scalar(select(func.count()).select_from(ChangedFile)) == 25
        pr1 = session.scalar(select(PullRequest).where(PullRequest.node_id == "PR_1"))
        assert pr1 is not None
        assert pr1.changed_file_count == 25
        assert pr1.files_complete is True


def test_second_run_changes_nothing(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    seed_issue(evidence_db, repository_id=repository_id, number=1)
    source = FakeEvidenceSource([_raw_issue(1, comments=_page((_comment(),)))])
    service = _service(evidence_db, source)
    first = service.fetch("astral-sh/uv")
    assert first.complete == 1
    before = _snapshot(evidence_db)
    second = service.fetch("astral-sh/uv")
    assert second.selected == 0
    assert _snapshot(evidence_db) == before


def test_changed_files_are_capped_at_one_hundred(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    first = tuple(
        RawChangedFile(
            path=f"a/{index}.py",
            change_type="MODIFIED",
            additions=1,
            deletions=1,
        )
        for index in range(20)
    )
    second = tuple(
        RawChangedFile(
            path=f"b/{index}.py",
            change_type="ADDED",
            additions=2,
            deletions=0,
        )
        for index in range(80)
    )
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                state="CLOSED",
                state_reason="COMPLETED",
                closing=_page((_pr("PR_many", 10),)),
            )
        ]
    )
    source.file_pages[("PR_many", None)] = _page(first, next_cursor="file-page-2", total=105)
    source.file_pages[("PR_many", "file-page-2")] = _page(
        second, next_cursor="file-page-3", total=105
    )
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.complete == 1
    with Session(evidence_db) as session:
        state = session.get(IssueEvidenceState, issue_id)
        assert state is not None
        assert state.status == "complete"
        assert session.scalar(select(func.count()).select_from(ChangedFile)) == 100
        pull_request = session.scalar(select(PullRequest).where(PullRequest.node_id == "PR_many"))
        assert pull_request is not None
        assert pull_request.changed_file_count == 105
        assert pull_request.files_complete is False


def test_small_refresh_rechecks_stale_linked_open_pr(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    pull_request_id = seed_pull_request(
        evidence_db,
        "PR_stale_open",
        number=30,
        state="OPEN",
        merged_at=None,
        last_seen_at=T2,
    )
    seed_link(evidence_db, issue_id, pull_request_id)
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                closing=_page((_pr("PR_stale_open", 30, state="OPEN", merged_at=None),)),
            )
        ]
    )
    service = _service(evidence_db, source, now=T4)
    first = service.fetch("astral-sh/uv")
    assert first.selected == 1
    second = service.fetch("astral-sh/uv")
    assert second.selected == 0


def test_small_refresh_is_bounded(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    for number in (1, 2):
        issue_id = seed_issue(evidence_db, repository_id=repository_id, number=number)
        seed_state(evidence_db, issue_id)
        pull_request_id = seed_pull_request(
            evidence_db,
            f"PR_stale_{number}",
            number=30 + number,
            state="OPEN",
            merged_at=None,
            last_seen_at=T2,
        )
        seed_link(evidence_db, issue_id, pull_request_id)
    source = FakeEvidenceSource([_raw_issue(1), _raw_issue(2)])
    service = EvidenceFetchService(
        evidence_db,
        source,
        now=lambda: T4,
        open_pr_refresh_limit=1,
    )
    result = service.fetch("astral-sh/uv")
    assert result.selected == 1


def test_small_refresh_takes_the_oldest_linked_open_prs_first(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    for number, last_seen in ((1, T1), (2, T0), (3, T2)):
        issue_id = seed_issue(evidence_db, repository_id=repository_id, number=number)
        seed_state(evidence_db, issue_id)
        pull_request_id = seed_pull_request(
            evidence_db,
            f"PR_stale_order_{number}",
            number=30 + number,
            state="OPEN",
            merged_at=None,
            last_seen_at=last_seen,
        )
        seed_link(evidence_db, issue_id, pull_request_id)
    source = FakeEvidenceSource([_raw_issue(1), _raw_issue(2), _raw_issue(3)])
    service = EvidenceFetchService(
        evidence_db,
        source,
        now=lambda: T4,
        open_pr_refresh_limit=2,
    )
    result = service.fetch("astral-sh/uv")
    assert result.selected == 2
    assert len(source.fetch_calls) == 1
    assert set(source.fetch_calls[0]) == {node_for(1), node_for(2)}


def test_small_refresh_skips_fresh_open_pr(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    pull_request_id = seed_pull_request(
        evidence_db,
        "PR_fresh_open",
        number=30,
        state="OPEN",
        merged_at=None,
        last_seen_at=T4,
    )
    seed_link(evidence_db, issue_id, pull_request_id)
    source = FakeEvidenceSource([_raw_issue(1), _raw_issue(2)])
    result = _service(evidence_db, source, now=T4).fetch("astral-sh/uv")
    assert result.selected == 0


def test_resume_after_interruption(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    for number in (1, 2, 3):
        seed_issue(evidence_db, repository_id=repository_id, number=number)
    source = FakeEvidenceSource([_raw_issue(number) for number in (1, 2, 3)])
    service = _service(evidence_db, source, batch_size=1)
    source.interrupt_on_call = 2
    first = service.fetch("astral-sh/uv")
    assert first.selected == 3
    assert first.complete == 1
    assert first.interrupted is True
    assert first.interruption_error_type == "retry_exhausted"
    with Session(evidence_db) as session:
        states = list(session.scalars(select(IssueEvidenceState)))
        assert len(states) == 1
        assert states[0].status == "complete"
    source.interrupt_on_call = None
    second = service.fetch("astral-sh/uv")
    assert second.selected == 2
    assert second.complete == 2
    assert second.interrupted is False
    with Session(evidence_db) as session:
        assert session.scalar(select(func.count()).select_from(IssueEvidenceState)) == 3
        assert (
            session.scalar(
                select(func.count())
                .select_from(IssueEvidenceState)
                .where(IssueEvidenceState.status == "complete")
            )
            == 3
        )


def test_permanent_failure_of_one_issue_does_not_stop_others(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_issue(evidence_db, repository_id=repository_id, number=2)
    source = FakeEvidenceSource([_raw_issue(1), _raw_issue(2)])
    source.batch_failures.add(node_for(2))
    result = _service(evidence_db, source, batch_size=2).fetch("astral-sh/uv")
    assert result.complete == 1
    assert result.failed == 1
    assert result.error_types == (("NOT_FOUND", 1),)
    with Session(evidence_db) as session:
        states = {state.issue_id: state for state in session.scalars(select(IssueEvidenceState))}
        statuses = sorted(state.status for state in states.values())
        assert statuses == ["complete", "failed"]
        failed = next(state for state in states.values() if state.status == "failed")
        assert failed.error_type == "NOT_FOUND"


def test_incomplete_fetch_when_follow_page_fails(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_comment(evidence_db, issue_id, node_id="C_stale", body="This is stale.")
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                comments=_page((_comment("C_1"),), next_cursor="next", total=2),
            )
        ]
    )
    source.page_failures[("comment", "I_issue_1", "next")] = GraphQLResponseError(("INTERNAL",))
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.incomplete == 1
    with Session(evidence_db) as session:
        state = session.get(IssueEvidenceState, issue_id)
        assert state is not None
        assert state.status == "incomplete"
        assert state.error_type == "INTERNAL"
        assert state.links_complete is True
        comments = list(session.scalars(select(IssueComment)))
        assert {comment.node_id for comment in comments} == {"C_stale", "C_1"}
    # Incomplete rows are not retried unless explicitly requested.
    assert _service(evidence_db, source).fetch("astral-sh/uv").selected == 0


def test_complete_fetch_removes_stale_rows(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    old_pr = seed_pull_request(evidence_db, "PR_old", number=99)
    seed_link(evidence_db, issue_id, old_pr, source_key="old")
    seed_comment(evidence_db, issue_id, node_id="C_old", body="Old text.")
    source = FakeEvidenceSource(
        [_raw_issue(1, comments=_page((_comment("C_new"),)), closing=_page((_pr(),)))]
    )
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.complete == 1
    with Session(evidence_db) as session:
        comments = list(session.scalars(select(IssueComment)))
        assert [comment.node_id for comment in comments] == ["C_new"]
        links = list(session.scalars(select(IssuePullRequestLink)))
        assert len(links) == 1
        assert links[0].source_key == "all"


def test_commit_closer_created_from_associated_pull_request(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                state="CLOSED",
                state_reason="COMPLETED",
                timeline=_page((_closed_event(commit_id="COMMIT_1"),)),
            )
        ]
    )
    source.commit_pages["COMMIT_1"] = _page((_pr("PR_commit", 40),))
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.complete == 1
    with Session(evidence_db) as session:
        link = session.scalar(select(IssuePullRequestLink))
        assert link is not None
        assert link.source == "closed_event_commit"
        assert link.relation == "closing"
        assert link.source_key == "CE_1"
        state = session.get(IssueEvidenceState, issue_id)
        assert state is not None
        assert state.last_closed_at == T2
    evidence = StoredEvidenceProvider(evidence_db).get_many([node_for(1)])[node_for(1)]
    assert ResolutionLabel.CLOSED_BY_MERGED_PR in evidence.labels


def test_hostile_nul_is_removed_before_comment_storage(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    seed_issue(evidence_db, repository_id=repository_id, number=1)
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                comments=_page(
                    (
                        _comment(
                            "C_hostile",
                            "As a workaround, try this\x00\x01\x1b[31m\u200b option.",
                        ),
                    )
                ),
            )
        ]
    )
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.complete == 1
    with Session(evidence_db) as session:
        comment = session.scalar(select(IssueComment).where(IssueComment.node_id == "C_hostile"))
        assert comment is not None
        assert "\x00" not in comment.body
        assert "\x01" in comment.body
    evidence = StoredEvidenceProvider(evidence_db).get_many([node_for(1)])[node_for(1)]
    assert evidence.items
    assert evidence.items[0].comment is not None
    excerpt = evidence.items[0].comment.excerpt
    assert "\x00" not in excerpt
    assert "\x01" not in excerpt
    assert "\x1b" not in excerpt
    assert "\u200b" not in excerpt


def test_comment_text_fix_reference_is_looked_up_and_stored(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    seed_issue(evidence_db, repository_id=repository_id, number=1)
    source = FakeEvidenceSource(
        [
            _raw_issue(
                1,
                comments=_page(
                    (_comment("C_fix", "Should be resolved by #30 let us know if not!"),)
                ),
            )
        ]
    )
    source.lookup[("astral-sh/uv", 30)] = _pr("PR_fix", 30)
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.complete == 1
    with Session(evidence_db) as session:
        link = session.scalar(select(IssuePullRequestLink))
        assert link is not None
        assert link.source == "comment_text"
        assert link.source_key == "C_fix"
        assert link.relation == "mentioned"
    evidence = StoredEvidenceProvider(evidence_db).get_many([node_for(1)])[node_for(1)]
    assert ResolutionLabel.FIX_REPORTED_BY_TEAM in evidence.labels
    fix_items = [item for item in evidence.items if item.comment is not None]
    assert fix_items
    assert fix_items[0].comment is not None
    assert fix_items[0].comment.referenced_pull_requests == ("PR_fix",)


def test_work_list_includes_missing_failed_and_updated_issues(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    missing = seed_issue(evidence_db, repository_id=repository_id, number=1)
    failed = seed_issue(evidence_db, repository_id=repository_id, number=2)
    seed_state(evidence_db, failed, status="failed", error_type="request_error")
    stale = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=3,
        updated_at=datetime(2025, 1, 5, tzinfo=T0.tzinfo),
    )
    seed_state(evidence_db, stale, issue_updated_at=T1)
    current = seed_issue(evidence_db, repository_id=repository_id, number=4)
    seed_state(evidence_db, current)
    del missing
    source = FakeEvidenceSource([_raw_issue(1), _raw_issue(2), _raw_issue(3)])
    result = _service(evidence_db, source).fetch("astral-sh/uv")
    assert result.selected == 3
    with Session(evidence_db) as session:
        states = list(
            session.execute(
                select(Issue.number, IssueEvidenceState.status)
                .join(IssueEvidenceState, IssueEvidenceState.issue_id == Issue.id)
                .order_by(Issue.number)
            )
        )
        assert dict(states) == {1: "complete", 2: "complete", 3: "complete", 4: "complete"}


def test_no_user_name_is_requested_or_stored(
    evidence_db: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    queries = " ".join(
        [
            EVIDENCE_ISSUE_BATCH_QUERY,
            EVIDENCE_COMMENT_PAGE_QUERY,
            EVIDENCE_CLOSING_PAGE_QUERY,
            EVIDENCE_TIMELINE_PAGE_QUERY,
            EVIDENCE_XREF_PAGE_QUERY,
            EVIDENCE_COMMIT_PRS_QUERY,
            EVIDENCE_COMMIT_PRS_PAGE_QUERY,
            EVIDENCE_PR_FILES_QUERY,
            EVIDENCE_PR_FILES_PAGE_QUERY,
        ]
    )
    assert "login" not in queries.lower()
    raw_comment = {
        "__typename": "IssueComment",
        "id": "C_secret",
        "url": "https://github.com/astral-sh/uv/issues/1#issuecomment-secret",
        "body": "A comment body that goes only to the database.",
        "authorAssociation": "MEMBER",
        "author": {
            "__typename": "User",
            "id": "AUTHOR_ID_SENTINEL",
            "login": "AUTHOR_LOGIN_SENTINEL",
        },
        "isMinimized": False,
        "minimizedReason": None,
        "createdAt": "2025-01-01T00:00:00Z",
        "lastEditedAt": None,
    }
    parsed = _parse_comment(raw_comment, "AUTHOR_ID_SENTINEL")
    assert "AUTHOR_LOGIN_SENTINEL" not in repr(parsed)
    assert "AUTHOR_ID_SENTINEL" not in repr(parsed)
    assert parsed.is_issue_author is True
    comment_columns = {column.name for column in IssueComment.__table__.columns}
    assert "author_login" not in comment_columns
    assert "author_id" not in comment_columns
    assert {"author_association", "author_kind", "is_issue_author"} <= comment_columns
    repository_id = seed_repository(evidence_db)
    seed_issue(evidence_db, repository_id=repository_id, number=1)
    source = FakeEvidenceSource([_raw_issue(1, comments=_page((_comment(),)))])
    with caplog.at_level(logging.WARNING):
        _service(evidence_db, source).fetch("astral-sh/uv")
    assert "AUTHOR_LOGIN_SENTINEL" not in caplog.text
    assert "AUTHOR_ID_SENTINEL" not in caplog.text


def test_fetch_reports_progress_per_batch(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    for number in (1, 2, 3):
        seed_issue(evidence_db, repository_id=repository_id, number=number)
    seen: list[tuple[int, int]] = []
    service = EvidenceFetchService(
        evidence_db,
        FakeEvidenceSource([_raw_issue(number) for number in (1, 2, 3)]),
        batch_size=2,
        now=lambda: T4,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert service.fetch("astral-sh/uv").complete == 3
    assert seen == [(0, 3), (2, 3)]


def test_the_command_says_what_to_do_without_a_github_login(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def no_login() -> str:
        raise AuthenticationError(
            "GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login"
        )

    settings = replace(test_settings, allowed_repositories=("astral-sh/uv",))
    monkeypatch.setattr(evidence_command, "load_settings", lambda: settings)
    monkeypatch.setattr(evidence_command, "resolve_github_token", no_login)
    assert evidence_command.main(["fetch", "astral-sh/uv"]) == 1
    assert capsys.readouterr().err == (
        "error: GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login\n"
    )
