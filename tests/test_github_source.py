from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from issuesense.errors import GraphQLResponseError
from issuesense.github.models import FetchProblem
from issuesense.github.source import GitHubSource
from issuesense.history import build_text_history
from tests.factories import (
    T1,
    graphql_connection,
    raw_issue,
)


class QueueExecutor:
    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(
        self,
        query: str,
        variables: Mapping[str, object] | None = None,
    ) -> dict[str, Any]:
        self.calls.append((query, dict(variables or {})))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _page(
    issues: list[dict[str, Any]],
    *,
    has_next: bool = False,
    end_cursor: str | None = None,
    total_count: int | None = None,
) -> dict[str, Any]:
    return {
        "rateLimit": {"cost": 1, "remaining": 4_000, "resetAt": "2025-01-01T00:00:00Z"},
        "repository": {
            "id": "R_repo",
            "nameWithOwner": "owner/repo",
            "issues": {
                "totalCount": len(issues) if total_count is None else total_count,
                "pageInfo": {"hasNextPage": has_next, "endCursor": end_cursor},
                "edges": [
                    {"cursor": f"cursor-{position}", "node": issue}
                    for position, issue in enumerate(issues)
                ],
            },
        },
    }


def _nested_node(field: str, value: dict[str, Any]) -> dict[str, Any]:
    return {
        "rateLimit": {"cost": 1, "remaining": 4_000, "resetAt": "2025-01-01T00:00:00Z"},
        "node": {"__typename": "Issue", field: value},
    }


def _edit(
    node_id: str,
    edited_at: str,
    diff: str | None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "createdAt": edited_at,
        "editedAt": edited_at,
        "deletedAt": None,
        "diff": diff,
    }


def _rename(
    node_id: str,
    created_at: str,
    previous: str,
    current: str,
) -> dict[str, Any]:
    return {
        "__typename": "RENAMED_TITLE_EVENT",
        "id": node_id,
        "createdAt": created_at,
        "previousTitle": previous,
        "currentTitle": current,
    }


def test_empty_repository_page() -> None:
    executor = QueueExecutor([_page([], total_count=0)])
    page = GitHubSource(executor).fetch_issue_page("owner", "repo", cursor=None)
    assert page.repository_node_id == "R_repo"
    assert page.issues == ()
    assert page.total_count == 0
    assert page.has_next_page is False
    assert page.end_cursor is None


def test_multi_page_cursor_is_parsed_and_last_page_has_no_next_cursor() -> None:
    first = raw_issue(id="I_1", number=1)
    last = raw_issue(id="I_2", number=2)
    executor = QueueExecutor(
        [
            _page([first], has_next=True, end_cursor="page-1", total_count=2),
            _page([last], has_next=False, end_cursor="page-2", total_count=2),
        ]
    )
    source = GitHubSource(executor)
    page1 = source.fetch_issue_page("owner", "repo", cursor=None)
    page2 = source.fetch_issue_page("owner", "repo", cursor=page1.end_cursor)
    assert [issue.number for issue in page1.issues] == [1]
    assert page1.has_next_page
    assert page1.end_cursor == "page-1"
    assert [issue.number for issue in page2.issues] == [2]
    assert page2.has_next_page is False
    assert page2.end_cursor == "page-2"
    assert executor.calls[1][1]["cursor"] == "page-1"


def test_edits_timeline_and_labels_follow_nested_pages_to_the_end() -> None:
    issue = raw_issue(
        title="Third title",
        body="version two",
        lastEditedAt="2025-01-02T00:00:00Z",
        labels=graphql_connection(
            [{"name": "a-label"}],
            has_next=True,
            end_cursor="labels-1",
            total_count=2,
        ),
        userContentEdits=graphql_connection(
            [_edit("E2", "2025-01-02T00:00:00Z", "version two")],
            has_next=True,
            end_cursor="edits-1",
            total_count=2,
        ),
        timelineItems=graphql_connection(
            [_rename("R1", "2025-01-02T00:00:00Z", "First title", "Second title")],
            has_next=True,
            end_cursor="timeline-1",
            total_count=2,
        ),
    )
    executor = QueueExecutor(
        [
            _page([issue]),
            _nested_node(
                "labels",
                graphql_connection(
                    [{"name": "z-label"}],
                    has_next=False,
                    end_cursor=None,
                    total_count=2,
                ),
            ),
            _nested_node(
                "userContentEdits",
                graphql_connection(
                    [_edit("E1", "2025-01-01T00:00:00Z", "version one")],
                    has_next=False,
                    end_cursor=None,
                    total_count=2,
                ),
            ),
            _nested_node(
                "timelineItems",
                graphql_connection(
                    [_rename("R2", "2025-01-03T00:00:00Z", "Second title", "Third title")],
                    has_next=False,
                    end_cursor=None,
                    total_count=2,
                ),
            ),
        ]
    )
    result = GitHubSource(executor).fetch_issue_page("owner", "repo", cursor=None)
    fetched = result.issues[0]
    assert fetched.labels == ("a-label", "z-label")
    assert fetched.labels_complete
    assert fetched.edits_complete
    assert fetched.timeline_complete
    assert [edit.node_id for edit in fetched.edits] == ["E1", "E2"]
    assert [event.node_id for event in fetched.timeline] == ["R1", "R2"]
    history = build_text_history(fetched)
    assert history.title_recovery.value == "recovered"
    assert history.body_recovery.value == "recovered"
    assert "IssueEditPage" in executor.calls[2][0]
    assert "IssueTimelinePage" in executor.calls[3][0]


def test_nested_page_failure_marks_record_incomplete_with_an_issue_number() -> None:
    issue = raw_issue(
        body="version two",
        userContentEdits=graphql_connection(
            [
                {
                    "id": "E2",
                    "createdAt": T1.isoformat(),
                    "editedAt": T1.isoformat(),
                    "deletedAt": None,
                    "diff": "version two",
                }
            ],
            has_next=True,
            end_cursor="edits-1",
            total_count=2,
        ),
    )
    executor = QueueExecutor(
        [
            _page([issue]),
            GraphQLResponseError(("GRAPHQL_ERROR",), issue_number=101),
        ]
    )
    fetched = GitHubSource(executor).fetch_issue_page("owner", "repo", cursor=None).issues[0]
    assert fetched.edits_complete is False
    assert fetched.fetch_problems == (FetchProblem(issue_number=101, error_type="GRAPHQL_ERROR"),)


def test_incremental_page_query_uses_since_and_updated_order() -> None:
    since = datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)
    executor = QueueExecutor([_page([])])
    GitHubSource(executor).fetch_issue_page(
        "owner",
        "repo",
        cursor=None,
        since=since,
    )
    query, variables = executor.calls[0]
    assert "IssuePageIncremental" in query
    assert "UPDATED_AT" in query
    assert variables["since"] == "2025-01-02T03:04:05Z"


def test_repository_overview_reads_total_count() -> None:
    executor = QueueExecutor(
        [
            {
                "rateLimit": {
                    "cost": 1,
                    "remaining": 4_000,
                    "resetAt": "2025-01-01T00:00:00Z",
                },
                "repository": {
                    "id": "R_repo",
                    "nameWithOwner": "owner/repo",
                    "issues": {"totalCount": 12},
                },
            }
        ]
    )
    overview = GitHubSource(executor).repository_overview("owner", "repo")
    assert overview.total_count == 12
    assert overview.node_id == "R_repo"
    assert overview.name_with_owner == "owner/repo"
