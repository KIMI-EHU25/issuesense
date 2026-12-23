"""In-memory IssueSource used by database-backed service tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from issuesense.errors import GraphQLResponseError, InvalidCursorError, RetryLimitError
from issuesense.github.models import (
    IssueData,
    IssueIdentifier,
    IssueIdentifierPage,
    IssuePage,
    NodeLookup,
    RepositoryOverview,
)


@dataclass(frozen=True)
class PageCall:
    cursor: str | None
    since: datetime | None
    page_size: int | None


class StubSource:
    def __init__(
        self,
        issues: Sequence[IssueData],
        *,
        repo_name: str = "owner/repo",
        repo_node_id: str = "R_repo",
        lookups: Mapping[str, NodeLookup] | None = None,
    ) -> None:
        self.issues = list(issues)
        self.repo_name = repo_name
        self.repo_node_id = repo_node_id
        self.lookups = dict(lookups or {})
        self.page_calls: list[PageCall] = []
        self.identifier_calls: list[PageCall] = []
        self.overview_calls: list[datetime | None] = []
        self.lookup_calls: list[str] = []
        self.fetch_by_node_calls: list[str] = []
        self.invalid_cursor_on_calls: set[int] = set()
        self.graphql_fail_page_sizes: set[int] = set()
        self.retry_fail_page_sizes: set[int] = set()
        self.graphql_fail_numbers: set[int] = set()
        self.retry_fail_numbers: set[int] = set()
        self.interrupt_on_call: int | None = None

    def repository_overview(
        self,
        owner: str,
        name: str,
        *,
        since: datetime | None = None,
    ) -> RepositoryOverview:
        self.overview_calls.append(since)
        return RepositoryOverview(
            node_id=self.repo_node_id,
            name_with_owner=self.repo_name,
            total_count=len(self._ordered(since)),
        )

    def fetch_issue_page(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssuePage:
        self.page_calls.append(PageCall(cursor=cursor, since=since, page_size=page_size))
        call_number = len(self.page_calls)
        if self.interrupt_on_call == call_number:
            raise KeyboardInterrupt("simulated worker interruption")
        if call_number in self.invalid_cursor_on_calls:
            raise InvalidCursorError("GitHub rejected the pagination cursor")

        ordered = self._ordered(since)
        start = self._offset(cursor)
        size = page_size if page_size is not None else 25
        if page_size in self.graphql_fail_page_sizes:
            raise GraphQLResponseError(("GRAPHQL_ERROR",))
        if page_size in self.retry_fail_page_sizes:
            raise RetryLimitError("GitHub request failed after retries")
        chunk = ordered[start : start + size]
        bad_graphql = [issue.number for issue in chunk if issue.number in self.graphql_fail_numbers]
        if bad_graphql:
            raise GraphQLResponseError(("GRAPHQL_ERROR",), issue_number=bad_graphql[0])
        bad_retry = [issue.number for issue in chunk if issue.number in self.retry_fail_numbers]
        if bad_retry:
            raise RetryLimitError("GitHub request failed after retries")

        end = start + len(chunk)
        has_next = end < len(ordered)
        end_cursor = f"cursor:{end}" if ordered else None
        return IssuePage(
            repository_node_id=self.repo_node_id,
            repository_name=self.repo_name,
            issues=tuple(chunk),
            total_count=len(ordered),
            end_cursor=end_cursor,
            has_next_page=has_next,
        )

    def fetch_issue_identifiers(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssueIdentifierPage:
        self.identifier_calls.append(PageCall(cursor=cursor, since=since, page_size=page_size))
        ordered = self._ordered(since)
        start = self._offset(cursor)
        size = page_size if page_size is not None else 25
        chunk = ordered[start : start + size]
        end = start + len(chunk)
        return IssueIdentifierPage(
            repository_node_id=self.repo_node_id,
            repository_name=self.repo_name,
            issues=tuple(
                IssueIdentifier(
                    typename="Issue",
                    node_id=issue.node_id,
                    number=issue.number,
                )
                for issue in chunk
            ),
            total_count=len(ordered),
            end_cursor=f"cursor:{end}" if ordered else None,
            has_next_page=end < len(ordered),
        )

    def lookup_node(self, node_id: str) -> NodeLookup:
        self.lookup_calls.append(node_id)
        return self.lookups.get(
            node_id,
            NodeLookup(kind="issue", repository_name=self.repo_name),
        )

    def fetch_issue_by_node(self, node_id: str) -> IssueData | None:
        self.fetch_by_node_calls.append(node_id)
        for issue in self.issues:
            if issue.node_id == node_id:
                return issue
        return None

    def _ordered(self, since: datetime | None) -> list[IssueData]:
        if since is None:
            return sorted(self.issues, key=lambda issue: (issue.created_at, issue.number))
        included = [issue for issue in self.issues if issue.updated_at >= since]
        return sorted(included, key=lambda issue: (issue.updated_at, issue.number))

    @staticmethod
    def _offset(cursor: str | None) -> int:
        if cursor is None:
            return 0
        if not cursor.startswith("cursor:"):
            raise InvalidCursorError("GitHub rejected the pagination cursor")
        try:
            return int(cursor.split(":", 1)[1])
        except ValueError as exc:
            raise InvalidCursorError("GitHub rejected the pagination cursor") from exc
