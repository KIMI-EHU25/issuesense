from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest

from issuesense.errors import (
    GitHubSchemaError,
    GraphQLResponseError,
    InvalidCursorError,
    RetryLimitError,
)
from issuesense.github.models import FetchProblem, parse_timeline_event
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
        "__typename": "RenamedTitleEvent",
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
    assert [edit.node_id for edit in fetched.edits] == ["E2", "E1"]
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
    assert fetched.fetch_problems == (
        FetchProblem(issue_number=101, error_type="GRAPHQL_ERROR"),
        FetchProblem(issue_number=101, error_type="edits_count_mismatch"),
    )


@pytest.mark.parametrize("field", ["labels", "userContentEdits", "timelineItems"])
def test_a_network_outage_in_a_nested_page_is_not_a_fault_of_the_issue(field: str) -> None:
    nodes = {
        "labels": {"name": "a-label"},
        "userContentEdits": _edit("E2", "2025-01-02T00:00:00Z", "version two"),
        "timelineItems": _rename("R1", "2025-01-02T00:00:00Z", "First title", "Second title"),
    }
    more = graphql_connection([nodes[field]], has_next=True, end_cursor="next", total_count=2)
    executor = QueueExecutor([_page([raw_issue(**{field: more})]), RetryLimitError("no network")])
    with pytest.raises(RetryLimitError):
        GitHubSource(executor).fetch_issue_page("owner", "repo", cursor=None)


def test_total_count_mismatch_marks_all_nested_connections_incomplete() -> None:
    issue = raw_issue(
        labels=graphql_connection([{"name": "a-label"}], total_count=2),
        userContentEdits=graphql_connection(
            [_edit("E1", "2025-01-01T00:00:00Z", "example body")],
            total_count=2,
        ),
        timelineItems=graphql_connection(
            [_rename("R1", "2025-01-02T00:00:00Z", "First title", "Second title")],
            total_count=2,
        ),
    )
    fetched = (
        GitHubSource(QueueExecutor([_page([issue])]))
        .fetch_issue_page("owner", "repo", cursor=None)
        .issues[0]
    )
    assert fetched.labels_complete is False
    assert fetched.edits_complete is False
    assert fetched.timeline_complete is False
    error_types = {problem.error_type for problem in fetched.fetch_problems}
    assert error_types == {
        "labels_count_mismatch",
        "edits_count_mismatch",
        "timeline_count_mismatch",
    }


def test_nested_invalid_cursor_restarts_that_connection_once_from_first_page() -> None:
    issue = raw_issue(
        body="version two",
        lastEditedAt="2025-01-02T00:00:00Z",
        userContentEdits=graphql_connection(
            [_edit("E2", "2025-01-02T00:00:00Z", "version two")],
            has_next=True,
            end_cursor="bad-cursor",
            total_count=2,
        ),
    )
    retry_page = _nested_node(
        "userContentEdits",
        graphql_connection(
            [
                _edit("E2", "2025-01-02T00:00:00Z", "version two"),
                _edit("E1", "2025-01-01T00:00:00Z", "version one"),
            ],
            has_next=False,
            total_count=2,
        ),
    )
    executor = QueueExecutor(
        [
            _page([issue]),
            InvalidCursorError("GitHub rejected the pagination cursor"),
            retry_page,
        ]
    )
    fetched = GitHubSource(executor).fetch_issue_page("owner", "repo", cursor=None).issues[0]
    assert executor.calls[1][1]["cursor"] == "bad-cursor"
    assert executor.calls[2][1]["cursor"] is None
    assert fetched.edits_complete
    assert fetched.fetch_problems == ()
    history = build_text_history(fetched)
    assert history.body_recovery.value == "recovered"


def test_nested_invalid_cursor_after_restart_marks_record_incomplete() -> None:
    issue = raw_issue(
        body="version two",
        userContentEdits=graphql_connection(
            [_edit("E2", "2025-01-02T00:00:00Z", "version two")],
            has_next=True,
            end_cursor="bad-cursor",
            total_count=2,
        ),
    )
    retry_page = _nested_node(
        "userContentEdits",
        graphql_connection(
            [_edit("E2", "2025-01-02T00:00:00Z", "version two")],
            has_next=True,
            end_cursor="still-bad",
            total_count=2,
        ),
    )
    executor = QueueExecutor(
        [
            _page([issue]),
            InvalidCursorError("GitHub rejected the pagination cursor"),
            retry_page,
            InvalidCursorError("GitHub rejected the pagination cursor"),
        ]
    )
    fetched = GitHubSource(executor).fetch_issue_page("owner", "repo", cursor=None).issues[0]
    assert fetched.edits_complete is False
    assert "invalid_cursor" in {problem.error_type for problem in fetched.fetch_problems}
    assert sum(1 for _, variables in executor.calls if variables.get("cursor") is None) == 2


def test_unknown_timeline_typename_is_a_schema_error() -> None:
    with pytest.raises(GitHubSchemaError):
        parse_timeline_event({"__typename": "RENAMED_TITLE_EVENT"})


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


def test_identifier_page_is_parsed_for_single_issue_isolation() -> None:
    response = {
        "rateLimit": {"cost": 1, "remaining": 4_000, "resetAt": "2025-01-01T00:00:00Z"},
        "repository": {
            "id": "R_repo",
            "nameWithOwner": "owner/repo",
            "issues": {
                "totalCount": 1,
                "pageInfo": {"hasNextPage": False, "endCursor": "cursor-1"},
                "edges": [
                    {
                        "cursor": "cursor-1",
                        "node": {"__typename": "Issue", "id": "I_1", "number": 1},
                    }
                ],
            },
        },
    }
    executor = QueueExecutor([response])
    page = GitHubSource(executor).fetch_issue_identifiers("owner", "repo", cursor=None, page_size=1)
    assert page.total_count == 1
    assert page.end_cursor == "cursor-1"
    assert page.has_next_page is False
    assert page.issues[0].node_id == "I_1"
    assert page.issues[0].number == 1
