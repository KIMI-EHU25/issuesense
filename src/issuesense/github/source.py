"""Issue-level GitHub GraphQL operations, including nested pagination."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from typing import Any, Literal, Protocol

from issuesense.errors import (
    GitHubRequestError,
    GitHubSchemaError,
    GraphQLResponseError,
    InvalidCursorError,
    RepositoryNotFoundError,
    RetryLimitError,
)
from issuesense.github.models import (
    FetchProblem,
    IssueData,
    IssueIdentifier,
    IssueIdentifierPage,
    IssuePage,
    NodeLookup,
    RepositoryOverview,
    parse_edit_node,
    parse_issue_node,
    parse_timeline_event,
)
from issuesense.github.queries import (
    ISSUE_BY_NODE_QUERY,
    ISSUE_EDIT_PAGE_QUERY,
    ISSUE_ID_PAGE_FULL_QUERY,
    ISSUE_ID_PAGE_INCREMENTAL_QUERY,
    ISSUE_LABEL_PAGE_QUERY,
    ISSUE_PAGE_FULL_QUERY,
    ISSUE_PAGE_INCREMENTAL_QUERY,
    ISSUE_TIMELINE_PAGE_QUERY,
    NODE_LOOKUP_QUERY,
    REPOSITORY_OVERVIEW_FULL_QUERY,
    REPOSITORY_OVERVIEW_INCREMENTAL_QUERY,
)
from issuesense.timeutil import format_github_datetime


class GraphQLExecutor(Protocol):
    def execute(
        self,
        query: str,
        variables: Mapping[str, object] | None = None,
    ) -> dict[str, Any]: ...


class GitHubSource:
    """GraphQL reads for issues and their nested history."""

    def __init__(
        self,
        client: GraphQLExecutor,
        *,
        page_size: int = 25,
        history_page_size: int = 50,
        label_page_size: int = 50,
    ) -> None:
        self._client = client
        self._page_size = page_size
        self._history_page_size = history_page_size
        self._label_page_size = label_page_size

    def repository_overview(
        self,
        owner: str,
        name: str,
        *,
        since: datetime | None = None,
    ) -> RepositoryOverview:
        variables: dict[str, object] = {"owner": owner, "name": name}
        if since is None:
            query = REPOSITORY_OVERVIEW_FULL_QUERY
        else:
            query = REPOSITORY_OVERVIEW_INCREMENTAL_QUERY
            variables["since"] = format_github_datetime(since)
        data = self._client.execute(query, variables)
        repository = _optional_object(data.get("repository"), "repository")
        if repository is None:
            raise RepositoryNotFoundError("The configured GitHub repository was not found")
        issues = _object(repository.get("issues"), "repository.issues")
        return RepositoryOverview(
            node_id=_string(repository, "id", "repository.id"),
            name_with_owner=_string(repository, "nameWithOwner", "repository.nameWithOwner"),
            total_count=_integer(issues, "totalCount", "repository.issues.totalCount"),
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
        variables: dict[str, object] = {
            "owner": owner,
            "name": name,
            "cursor": cursor,
            "pageSize": page_size if page_size is not None else self._page_size,
            "labelPageSize": self._label_page_size,
            "historyPageSize": self._history_page_size,
        }
        if since is None:
            query = ISSUE_PAGE_FULL_QUERY
        else:
            query = ISSUE_PAGE_INCREMENTAL_QUERY
            variables["since"] = format_github_datetime(since)

        data = self._client.execute(query, variables)
        repository = _object(data.get("repository"), "repository")
        issues_connection = _object(repository.get("issues"), "repository.issues")
        page_info = _object(issues_connection.get("pageInfo"), "repository.issues.pageInfo")
        raw_edges = _array(issues_connection.get("edges"), "repository.issues.edges")
        issues: list[IssueData] = []
        for raw_edge in raw_edges:
            edge = _object(raw_edge, "repository.issues.edge")
            issue = parse_issue_node(edge.get("node"))
            issues.append(self._complete_nested(issue))

        has_next_page = _boolean(page_info, "hasNextPage", "repository.issues.pageInfo")
        end_cursor = _optional_string(page_info, "endCursor", "repository.issues.pageInfo")
        if has_next_page and end_cursor is None:
            raise GitHubSchemaError("GitHub schema mismatch: pagination has no end cursor")

        return IssuePage(
            repository_node_id=_string(repository, "id", "repository.id"),
            repository_name=_string(repository, "nameWithOwner", "repository.nameWithOwner"),
            issues=tuple(issues),
            total_count=_integer(issues_connection, "totalCount", "repository.issues.totalCount"),
            end_cursor=end_cursor,
            has_next_page=has_next_page,
        )

    def fetch_issue_by_node(self, node_id: str) -> IssueData | None:
        data = self._client.execute(
            ISSUE_BY_NODE_QUERY,
            {
                "id": node_id,
                "labelPageSize": self._label_page_size,
                "historyPageSize": self._history_page_size,
            },
        )
        raw_node = data.get("node")
        if raw_node is None:
            return None
        node = _object(raw_node, "node")
        if node.get("__typename") != "Issue":
            raise GitHubSchemaError("GitHub schema mismatch: node lookup returned a non-Issue")
        return self._complete_nested(parse_issue_node(node))

    def fetch_issue_identifiers(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssueIdentifierPage:
        variables: dict[str, object] = {
            "owner": owner,
            "name": name,
            "cursor": cursor,
            "pageSize": page_size if page_size is not None else self._page_size,
        }
        if since is None:
            query = ISSUE_ID_PAGE_FULL_QUERY
        else:
            query = ISSUE_ID_PAGE_INCREMENTAL_QUERY
            variables["since"] = format_github_datetime(since)
        data = self._client.execute(query, variables)
        repository = _object(data.get("repository"), "repository")
        connection = _object(repository.get("issues"), "repository.issues")
        page_info = _object(connection.get("pageInfo"), "repository.issues.pageInfo")
        has_next_page = _boolean(page_info, "hasNextPage", "repository.issues.pageInfo")
        end_cursor = _optional_string(page_info, "endCursor", "repository.issues.pageInfo")
        if has_next_page and end_cursor is None:
            raise GitHubSchemaError("GitHub schema mismatch: pagination has no end cursor")
        raw_edges = _array(connection.get("edges"), "repository.issues.edges")
        identifiers: list[IssueIdentifier] = []
        for raw_edge in raw_edges:
            edge = _object(raw_edge, "repository.issues.edge")
            node = _object(edge.get("node"), "repository.issues.edge.node")
            identifiers.append(
                IssueIdentifier(
                    typename=_string(node, "__typename", "issue.__typename"),
                    node_id=_string(node, "id", "issue.id"),
                    number=_integer(node, "number", "issue.number"),
                )
            )
        return IssueIdentifierPage(
            repository_node_id=_string(repository, "id", "repository.id"),
            repository_name=_string(repository, "nameWithOwner", "repository.nameWithOwner"),
            issues=tuple(identifiers),
            total_count=_integer(connection, "totalCount", "repository.issues.totalCount"),
            end_cursor=end_cursor,
            has_next_page=has_next_page,
        )

    def lookup_node(self, node_id: str) -> NodeLookup:
        data = self._client.execute(NODE_LOOKUP_QUERY, {"id": node_id})
        raw_node = data.get("node")
        if raw_node is None:
            return NodeLookup(kind="missing", repository_name=None)
        node = _object(raw_node, "node")
        typename = _optional_string(node, "__typename", "node.__typename")
        if typename != "Issue":
            return NodeLookup(kind="non_issue", repository_name=None)
        repository = _optional_object(node.get("repository"), "node.repository")
        repository_name = (
            _optional_string(repository, "nameWithOwner", "node.repository.nameWithOwner")
            if repository is not None
            else None
        )
        return NodeLookup(kind="issue", repository_name=repository_name)

    def _complete_nested(self, issue: IssueData) -> IssueData:
        current = issue
        current = self._complete_labels(current)
        current = self._complete_edits(current)
        current = self._complete_timeline(current)
        return self._validate_totals(current)

    def _complete_labels(self, issue: IssueData) -> IssueData:
        current = issue
        restarted = False
        restart_from_start = False
        while current.labels_has_next or restart_from_start:
            cursor = None if restart_from_start else current.labels_end_cursor
            if cursor is None and not restart_from_start:
                return self._nested_failure(current, "labels", "missing_cursor")
            restart_from_start = False
            try:
                data = self._client.execute(
                    ISSUE_LABEL_PAGE_QUERY,
                    {"id": current.node_id, "cursor": cursor, "pageSize": self._label_page_size},
                )
                connection = _node_connection(data, "labels")
                names, has_next, end_cursor, total_count = _label_values(connection)
            except InvalidCursorError:
                if restarted:
                    return self._nested_failure(current, "labels", "invalid_cursor")
                restarted = True
                current = replace(
                    current,
                    labels=(),
                    labels_has_next=True,
                    labels_end_cursor=None,
                    labels_complete=False,
                )
                restart_from_start = True
                continue
            except (
                GraphQLResponseError,
                GitHubRequestError,
                RetryLimitError,
                GitHubSchemaError,
            ) as exc:
                return self._nested_failure(current, "labels", _problem_type(exc))
            merged = tuple(sorted({*current.labels, *names}))
            current = replace(
                current,
                labels=merged,
                labels_has_next=has_next,
                labels_end_cursor=end_cursor,
                labels_complete=not has_next,
                labels_total_count=total_count,
            )
        return current

    def _complete_edits(self, issue: IssueData) -> IssueData:
        current = issue
        restarted = False
        restart_from_start = False
        while current.edits_has_next or restart_from_start:
            cursor = None if restart_from_start else current.edits_end_cursor
            if cursor is None and not restart_from_start:
                return self._nested_failure(current, "edits", "missing_cursor")
            restart_from_start = False
            try:
                data = self._client.execute(
                    ISSUE_EDIT_PAGE_QUERY,
                    {"id": current.node_id, "cursor": cursor, "pageSize": self._history_page_size},
                )
                connection = _node_connection(data, "userContentEdits")
                nodes, has_next, end_cursor, total_count = _connection_nodes(
                    connection, "userContentEdits"
                )
                parsed = tuple(parse_edit_node(node) for node in nodes)
            except InvalidCursorError:
                if restarted:
                    return self._nested_failure(current, "edits", "invalid_cursor")
                restarted = True
                current = replace(
                    current,
                    edits=(),
                    edits_has_next=True,
                    edits_end_cursor=None,
                    edits_complete=False,
                )
                restart_from_start = True
                continue
            except (
                GraphQLResponseError,
                GitHubRequestError,
                RetryLimitError,
                GitHubSchemaError,
            ) as exc:
                return self._nested_failure(current, "edits", _problem_type(exc))
            by_id = {edit.node_id: edit for edit in (*current.edits, *parsed)}
            current = replace(
                current,
                edits=tuple(by_id.values()),
                edits_has_next=has_next,
                edits_end_cursor=end_cursor,
                edits_complete=not has_next,
                edits_total_count=total_count,
            )
        return current

    def _complete_timeline(self, issue: IssueData) -> IssueData:
        current = issue
        restarted = False
        restart_from_start = False
        while current.timeline_has_next or restart_from_start:
            cursor = None if restart_from_start else current.timeline_end_cursor
            if cursor is None and not restart_from_start:
                return self._nested_failure(current, "timeline", "missing_cursor")
            restart_from_start = False
            try:
                data = self._client.execute(
                    ISSUE_TIMELINE_PAGE_QUERY,
                    {"id": current.node_id, "cursor": cursor, "pageSize": self._history_page_size},
                )
                connection = _node_connection(data, "timelineItems")
                nodes, has_next, end_cursor, total_count = _connection_nodes(
                    connection, "timelineItems"
                )
                parsed_timeline = tuple(parse_timeline_event(node) for node in nodes)
            except InvalidCursorError:
                if restarted:
                    return self._nested_failure(current, "timeline", "invalid_cursor")
                restarted = True
                current = replace(
                    current,
                    timeline=(),
                    timeline_has_next=True,
                    timeline_end_cursor=None,
                    timeline_complete=False,
                )
                restart_from_start = True
                continue
            except (
                GraphQLResponseError,
                GitHubRequestError,
                RetryLimitError,
                GitHubSchemaError,
            ) as exc:
                return self._nested_failure(current, "timeline", _problem_type(exc))
            existing_ids = {
                event.node_id for event in current.timeline if event.node_id is not None
            }
            new_events = tuple(
                event
                for event in parsed_timeline
                if event.node_id is None or event.node_id not in existing_ids
            )
            current = replace(
                current,
                timeline=current.timeline + new_events,
                timeline_has_next=has_next,
                timeline_end_cursor=end_cursor,
                timeline_complete=not has_next,
                timeline_total_count=total_count,
            )
        return current

    @staticmethod
    def _validate_totals(issue: IssueData) -> IssueData:
        current = issue
        problems = list(current.fetch_problems)
        if current.labels_total_count is not None and len(current.labels) != (
            current.labels_total_count
        ):
            current = replace(current, labels_complete=False)
            problems.append(FetchProblem(issue.number, "labels_count_mismatch"))
        if current.edits_total_count is not None and len(
            {edit.node_id for edit in current.edits}
        ) != (current.edits_total_count):
            current = replace(current, edits_complete=False)
            problems.append(FetchProblem(issue.number, "edits_count_mismatch"))
        if current.timeline_total_count is not None and len(current.timeline) != (
            current.timeline_total_count
        ):
            current = replace(current, timeline_complete=False)
            problems.append(FetchProblem(issue.number, "timeline_count_mismatch"))
        if problems:
            unique = list(dict.fromkeys(problems))
            current = replace(current, fetch_problems=tuple(unique))
        return current

    @staticmethod
    def _nested_failure(
        issue: IssueData,
        nested: Literal["labels", "edits", "timeline"],
        error_type: str,
    ) -> IssueData:
        problems = (
            *issue.fetch_problems,
            FetchProblem(issue_number=issue.number, error_type=error_type),
        )
        if nested == "labels":
            return replace(issue, labels_complete=False, fetch_problems=problems)
        if nested == "edits":
            return replace(issue, edits_complete=False, fetch_problems=problems)
        return replace(issue, timeline_complete=False, fetch_problems=problems)


def _node_connection(data: dict[str, Any], field_name: str) -> dict[str, Any]:
    node = _object(data.get("node"), "node")
    if node.get("__typename") != "Issue":
        raise GitHubSchemaError("GitHub schema mismatch: nested connection node is not an Issue")
    return _object(node.get(field_name), f"node.{field_name}")


def _connection_nodes(
    connection: dict[str, Any],
    field_name: str,
) -> tuple[list[object], bool, str | None, int]:
    page_info = _object(connection.get("pageInfo"), f"{field_name}.pageInfo")
    nodes = _array(connection.get("nodes"), f"{field_name}.nodes")
    has_next = _boolean(page_info, "hasNextPage", f"{field_name}.pageInfo.hasNextPage")
    end_cursor = _optional_string(page_info, "endCursor", f"{field_name}.pageInfo.endCursor")
    if has_next and end_cursor is None:
        raise GitHubSchemaError("GitHub schema mismatch: nested pagination has no end cursor")
    total_count = _integer(connection, "totalCount", f"{field_name}.totalCount")
    return nodes, has_next, end_cursor, total_count


def _label_values(
    connection: dict[str, Any],
) -> tuple[tuple[str, ...], bool, str | None, int]:
    nodes, has_next, end_cursor, total_count = _connection_nodes(connection, "labels")
    names = tuple(
        _string(_object(node, "labels.node"), "name", "labels.node.name") for node in nodes
    )
    return names, has_next, end_cursor, total_count


def _problem_type(exc: Exception) -> str:
    if isinstance(exc, GraphQLResponseError):
        return exc.error_type
    if isinstance(exc, RetryLimitError):
        return "retry_exhausted"
    if isinstance(exc, GitHubRequestError):
        return "request_error"
    return "schema_error"


def _object(value: object, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _optional_object(value: object, field_name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    return _object(value, field_name)


def _array(value: object, field_name: str) -> list[object]:
    if not isinstance(value, list):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _string(data: dict[str, Any], field_name: str, path: str) -> str:
    value = data.get(field_name)
    if not isinstance(value, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _optional_string(data: dict[str, Any], field_name: str, path: str) -> str | None:
    value = data.get(field_name)
    if value is not None and not isinstance(value, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _integer(data: dict[str, Any], field_name: str, path: str) -> int:
    value = data.get(field_name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _boolean(data: dict[str, Any], field_name: str, path: str) -> bool:
    value = data.get(field_name)
    if not isinstance(value, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value
