"""Typed views of the GitHub issue data returned by GraphQL."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from issuesense.errors import GitHubSchemaError
from issuesense.timeutil import parse_github_datetime

KNOWN_TIMELINE_TYPENAMES = frozenset(
    {
        "RenamedTitleEvent",
        "MarkedAsDuplicateEvent",
        "UnmarkedAsDuplicateEvent",
        "ClosedEvent",
        "ReopenedEvent",
        "TransferredEvent",
    }
)


@dataclass(frozen=True)
class DuplicateTarget:
    typename: str | None
    node_id: str | None
    number: int | None
    repository: str | None
    created_at: datetime | None


@dataclass(frozen=True)
class IssueEdit:
    node_id: str
    created_at: datetime | None
    edited_at: datetime
    deleted_at: datetime | None
    diff: str | None = field(repr=False)


@dataclass(frozen=True)
class TimelineEvent:
    typename: str
    node_id: str | None
    created_at: datetime | None
    previous_title: str | None = field(default=None, repr=False)
    current_title: str | None = field(default=None, repr=False)
    actor_login: str | None = field(default=None, repr=False)
    actor_typename: str | None = None
    is_cross_repository: bool | None = None
    canonical: DuplicateTarget | None = None
    state_reason: str | None = None


@dataclass(frozen=True)
class FetchProblem:
    issue_number: int | None
    error_type: str


@dataclass(frozen=True)
class IssueData:
    node_id: str
    number: int
    title: str = field(repr=False)
    body: str | None = field(repr=False)
    state: str
    state_reason: str | None
    created_at: datetime
    updated_at: datetime
    closed_at: datetime | None
    last_edited_at: datetime | None
    url: str
    author_login: str | None = field(repr=False)
    labels: tuple[str, ...]
    duplicate_of: DuplicateTarget | None
    edits: tuple[IssueEdit, ...]
    timeline: tuple[TimelineEvent, ...]
    labels_has_next: bool = False
    labels_end_cursor: str | None = None
    edits_has_next: bool = False
    edits_end_cursor: str | None = None
    timeline_has_next: bool = False
    timeline_end_cursor: str | None = None
    labels_complete: bool = True
    edits_complete: bool = True
    timeline_complete: bool = True
    labels_total_count: int | None = None
    edits_total_count: int | None = None
    timeline_total_count: int | None = None
    fetch_problems: tuple[FetchProblem, ...] = ()


@dataclass(frozen=True)
class IssuePage:
    repository_node_id: str
    repository_name: str
    issues: tuple[IssueData, ...]
    total_count: int
    end_cursor: str | None
    has_next_page: bool


@dataclass(frozen=True)
class IssueIdentifier:
    typename: str
    node_id: str
    number: int


@dataclass(frozen=True)
class IssueIdentifierPage:
    repository_node_id: str
    repository_name: str
    issues: tuple[IssueIdentifier, ...]
    total_count: int
    end_cursor: str | None
    has_next_page: bool


@dataclass(frozen=True)
class RepositoryOverview:
    node_id: str
    name_with_owner: str
    total_count: int


@dataclass(frozen=True)
class NodeLookup:
    kind: str
    repository_name: str | None


def parse_issue_node(raw: object) -> IssueData:
    data = _mapping(raw, "issue")
    if data.get("__typename") != "Issue":
        raise GitHubSchemaError("GitHub schema mismatch: issue connection returned a non-Issue")

    labels_connection = _mapping(data.get("labels"), "issue.labels")
    labels_nodes = _list(labels_connection.get("nodes"), "issue.labels.nodes")
    label_names = tuple(
        sorted(
            {
                _str(_mapping(node, "issue.labels.node"), "name", "issue.labels.node.name")
                for node in labels_nodes
            }
        )
    )
    labels_page_info = _mapping(labels_connection.get("pageInfo"), "issue.labels.pageInfo")

    edits_connection = _mapping(data.get("userContentEdits"), "issue.userContentEdits")
    edit_nodes = _list(edits_connection.get("nodes"), "issue.userContentEdits.nodes")
    edits = tuple(parse_edit_node(node) for node in edit_nodes)
    edits_page_info = _mapping(edits_connection.get("pageInfo"), "issue.userContentEdits.pageInfo")

    timeline_connection = _mapping(data.get("timelineItems"), "issue.timelineItems")
    timeline_nodes = _list(timeline_connection.get("nodes"), "issue.timelineItems.nodes")
    timeline = tuple(parse_timeline_event(node) for node in timeline_nodes)
    timeline_page_info = _mapping(
        timeline_connection.get("pageInfo"), "issue.timelineItems.pageInfo"
    )

    author = _optional_mapping(data.get("author"), "issue.author")
    author_login = (
        _optional_str(author, "login", "issue.author.login") if author is not None else None
    )

    return IssueData(
        node_id=_str(data, "id", "issue.id"),
        number=_int(data, "number", "issue.number"),
        title=_str(data, "title", "issue.title"),
        body=_optional_str(data, "body", "issue.body"),
        state=_str(data, "state", "issue.state"),
        state_reason=_optional_str(data, "stateReason", "issue.stateReason"),
        created_at=_datetime(data, "createdAt", "issue.createdAt"),
        updated_at=_datetime(data, "updatedAt", "issue.updatedAt"),
        closed_at=_optional_datetime(data, "closedAt", "issue.closedAt"),
        last_edited_at=_optional_datetime(data, "lastEditedAt", "issue.lastEditedAt"),
        url=_str(data, "url", "issue.url"),
        author_login=author_login,
        labels=label_names,
        duplicate_of=parse_duplicate_target(data.get("duplicateOf"), "issue.duplicateOf"),
        edits=edits,
        timeline=timeline,
        labels_has_next=_bool(labels_page_info, "hasNextPage", "issue.labels.pageInfo"),
        labels_end_cursor=_optional_str(labels_page_info, "endCursor", "issue.labels.pageInfo"),
        edits_has_next=_bool(edits_page_info, "hasNextPage", "issue.userContentEdits.pageInfo"),
        edits_end_cursor=_optional_str(
            edits_page_info, "endCursor", "issue.userContentEdits.pageInfo"
        ),
        timeline_has_next=_bool(timeline_page_info, "hasNextPage", "issue.timelineItems.pageInfo"),
        timeline_end_cursor=_optional_str(
            timeline_page_info, "endCursor", "issue.timelineItems.pageInfo"
        ),
        labels_complete=not _bool(labels_page_info, "hasNextPage", "issue.labels.pageInfo"),
        edits_complete=not _bool(edits_page_info, "hasNextPage", "issue.userContentEdits.pageInfo"),
        timeline_complete=not _bool(
            timeline_page_info, "hasNextPage", "issue.timelineItems.pageInfo"
        ),
        labels_total_count=_int(labels_connection, "totalCount", "issue.labels.totalCount"),
        edits_total_count=_int(edits_connection, "totalCount", "issue.userContentEdits.totalCount"),
        timeline_total_count=_int(
            timeline_connection, "totalCount", "issue.timelineItems.totalCount"
        ),
    )


def parse_edit_node(raw: object) -> IssueEdit:
    data = _mapping(raw, "edit")
    return IssueEdit(
        node_id=_str(data, "id", "edit.id"),
        created_at=_optional_datetime(data, "createdAt", "edit.createdAt"),
        edited_at=_datetime(data, "editedAt", "edit.editedAt"),
        deleted_at=_optional_datetime(data, "deletedAt", "edit.deletedAt"),
        diff=_optional_str(data, "diff", "edit.diff"),
    )


def parse_timeline_event(raw: object) -> TimelineEvent:
    data = _mapping(raw, "timeline event")
    typename = _str(data, "__typename", "timeline event.__typename")
    if typename not in KNOWN_TIMELINE_TYPENAMES:
        raise GitHubSchemaError("GitHub schema mismatch: unsupported timeline event typename")
    actor = _optional_mapping(data.get("actor"), "timeline event.actor")
    actor_login: str | None = None
    actor_typename: str | None = None
    if actor is not None:
        actor_login = _optional_str(actor, "login", "timeline event.actor.login")
        actor_typename = _optional_str(actor, "__typename", "timeline event.actor.__typename")

    canonical_value = data.get("canonical")
    if typename == "ClosedEvent":
        canonical_value = data.get("duplicateOf")

    return TimelineEvent(
        typename=typename,
        node_id=_optional_str(data, "id", "timeline event.id"),
        created_at=_optional_datetime(data, "createdAt", "timeline event.createdAt"),
        previous_title=_optional_str(data, "previousTitle", "timeline event.previousTitle"),
        current_title=_optional_str(data, "currentTitle", "timeline event.currentTitle"),
        actor_login=actor_login,
        actor_typename=actor_typename,
        is_cross_repository=_optional_bool(
            data, "isCrossRepository", "timeline event.isCrossRepository"
        ),
        canonical=parse_duplicate_target(canonical_value, "timeline event.canonical"),
        state_reason=_optional_str(data, "stateReason", "timeline event.stateReason"),
    )


def parse_duplicate_target(raw: object, field_name: str) -> DuplicateTarget | None:
    if raw is None:
        return None
    data = _mapping(raw, field_name)
    typename = _optional_str(data, "__typename", f"{field_name}.__typename")
    if typename != "Issue":
        return DuplicateTarget(
            typename=typename,
            node_id=None,
            number=None,
            repository=None,
            created_at=None,
        )

    repository = _optional_mapping(data.get("repository"), f"{field_name}.repository")
    repository_name = (
        _optional_str(repository, "nameWithOwner", f"{field_name}.repository.nameWithOwner")
        if repository is not None
        else None
    )
    return DuplicateTarget(
        typename=typename,
        node_id=_optional_str(data, "id", f"{field_name}.id"),
        number=_optional_int(data, "number", f"{field_name}.number"),
        repository=repository_name,
        created_at=_optional_datetime(data, "createdAt", f"{field_name}.createdAt"),
    )


def parse_connection_page(
    raw_connection: object,
    *,
    field_name: str,
    node_parser: Any,
) -> tuple[tuple[Any, ...], bool, str | None]:
    connection = _mapping(raw_connection, field_name)
    page_info = _mapping(connection.get("pageInfo"), f"{field_name}.pageInfo")
    raw_nodes = _list(connection.get("nodes"), f"{field_name}.nodes")
    parsed = tuple(node_parser(node) for node in raw_nodes)
    return (
        parsed,
        _bool(page_info, "hasNextPage", f"{field_name}.pageInfo.hasNextPage"),
        _optional_str(page_info, "endCursor", f"{field_name}.pageInfo.endCursor"),
    )


def _mapping(value: object, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _optional_mapping(value: object, field_name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    return _mapping(value, field_name)


def _list(value: object, field_name: str) -> list[object]:
    if not isinstance(value, list):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _str(data: dict[str, Any], key: str, field_name: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _optional_str(data: dict[str, Any], key: str, field_name: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _int(data: dict[str, Any], key: str, field_name: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _optional_int(data: dict[str, Any], key: str, field_name: str) -> int | None:
    value = data.get(key)
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _bool(data: dict[str, Any], key: str, field_name: str) -> bool:
    value = data.get(key)
    if not isinstance(value, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _optional_bool(data: dict[str, Any], key: str, field_name: str) -> bool | None:
    value = data.get(key)
    if value is not None and not isinstance(value, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field_name}")
    return value


def _datetime(data: dict[str, Any], key: str, field_name: str) -> datetime:
    return parse_github_datetime(data.get(key), field=field_name)


def _optional_datetime(data: dict[str, Any], key: str, field_name: str) -> datetime | None:
    value = data.get(key)
    if value is None:
        return None
    return parse_github_datetime(value, field=field_name)
