"""Hand-written, non-network fixtures for unit tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from issuesense.github.models import (
    DuplicateTarget,
    IssueData,
    IssueEdit,
    TimelineEvent,
)

T0 = datetime(2025, 1, 1, tzinfo=UTC)
T1 = datetime(2025, 1, 2, tzinfo=UTC)
T2 = datetime(2025, 1, 3, tzinfo=UTC)
T3 = datetime(2025, 1, 4, tzinfo=UTC)
T4 = datetime(2025, 1, 5, tzinfo=UTC)

DEFAULT_ISSUE = IssueData(
    node_id="I_test01",
    number=101,
    title="Example issue title",
    body="Example issue body",
    state="OPEN",
    state_reason=None,
    created_at=T0,
    updated_at=T1,
    closed_at=None,
    last_edited_at=None,
    url="https://example.test/owner/repo/issues/101",
    author_login="author1",
    labels=("bug",),
    duplicate_of=None,
    edits=(),
    timeline=(),
)


def make_issue(**changes: Any) -> IssueData:
    return replace(DEFAULT_ISSUE, **changes)


def make_target(
    number: int,
    *,
    node_id: str | None = None,
    repository: str = "owner/repo",
    created_at: datetime = T0,
    typename: str = "Issue",
) -> DuplicateTarget:
    if typename != "Issue":
        return DuplicateTarget(
            typename=typename,
            node_id=None,
            number=None,
            repository=None,
            created_at=None,
        )
    return DuplicateTarget(
        typename=typename,
        node_id=node_id if node_id is not None else f"I_target{number}",
        number=number,
        repository=repository,
        created_at=created_at,
    )


def make_edit(
    node_id: str,
    edited_at: datetime,
    diff: str | None,
    *,
    created_at: datetime | None = None,
    deleted_at: datetime | None = None,
) -> IssueEdit:
    return IssueEdit(
        node_id=node_id,
        created_at=created_at if created_at is not None else edited_at,
        edited_at=edited_at,
        deleted_at=deleted_at,
        diff=diff,
    )


def make_rename(
    node_id: str,
    created_at: datetime,
    previous_title: str | None,
    current_title: str | None,
) -> TimelineEvent:
    return TimelineEvent(
        typename="RENAMED_TITLE_EVENT",
        node_id=node_id,
        created_at=created_at,
        previous_title=previous_title,
        current_title=current_title,
    )


def make_marked(
    node_id: str,
    created_at: datetime,
    target: DuplicateTarget | None,
    *,
    actor_login: str | None = "author1",
    actor_typename: str | None = "User",
    is_cross_repository: bool = False,
) -> TimelineEvent:
    return TimelineEvent(
        typename="MARKED_AS_DUPLICATE_EVENT",
        node_id=node_id,
        created_at=created_at,
        actor_login=actor_login,
        actor_typename=actor_typename,
        is_cross_repository=is_cross_repository,
        canonical=target,
    )


def make_unmarked(
    node_id: str,
    created_at: datetime,
    target: DuplicateTarget | None,
    *,
    actor_login: str | None = "author1",
    actor_typename: str | None = "User",
) -> TimelineEvent:
    return TimelineEvent(
        typename="UNMARKED_AS_DUPLICATE_EVENT",
        node_id=node_id,
        created_at=created_at,
        actor_login=actor_login,
        actor_typename=actor_typename,
        canonical=target,
    )


def make_closed_duplicate(
    node_id: str,
    created_at: datetime,
    target: DuplicateTarget | None,
    *,
    actor_login: str | None = "author1",
    actor_typename: str | None = "User",
) -> TimelineEvent:
    return TimelineEvent(
        typename="CLOSED_EVENT",
        node_id=node_id,
        created_at=created_at,
        actor_login=actor_login,
        actor_typename=actor_typename,
        canonical=target,
        state_reason="DUPLICATE",
    )


def graphql_connection(
    nodes: list[dict[str, Any]],
    *,
    has_next: bool = False,
    end_cursor: str | None = None,
    total_count: int | None = None,
) -> dict[str, Any]:
    return {
        "totalCount": len(nodes) if total_count is None else total_count,
        "pageInfo": {"hasNextPage": has_next, "endCursor": end_cursor},
        "nodes": nodes,
    }


def raw_issue(
    **overrides: Any,
) -> dict[str, Any]:
    issue: dict[str, Any] = {
        "__typename": "Issue",
        "id": "I_test01",
        "number": 101,
        "title": "Example issue title",
        "body": "Example issue body",
        "state": "OPEN",
        "stateReason": None,
        "createdAt": "2025-01-01T00:00:00Z",
        "updatedAt": "2025-01-02T00:00:00Z",
        "closedAt": None,
        "lastEditedAt": None,
        "url": "https://example.test/owner/repo/issues/101",
        "author": {"login": "author1"},
        "labels": graphql_connection([{"name": "bug"}], total_count=1),
        "duplicateOf": None,
        "userContentEdits": graphql_connection([], total_count=0),
        "timelineItems": graphql_connection([], total_count=0),
    }
    issue.update(overrides)
    return issue
