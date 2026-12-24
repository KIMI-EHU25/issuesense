"""GraphQL source for the resolution-evidence fetch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

from issuesense.errors import (
    GitHubSchemaError,
    GraphQLResponseError,
    RepositoryNotFoundError,
)
from issuesense.github.evidence_models import (
    Page,
    PageInfo,
    RawChangedFile,
    RawComment,
    RawCrossReference,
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
    evidence_pr_lookup_query,
)


class EvidenceGraphQLExecutor(Protocol):
    def execute(
        self,
        query: str,
        variables: Mapping[str, object] | None = None,
    ) -> dict[str, Any]: ...


class EvidenceSource(Protocol):
    def fetch_issue_page(self, issue_node_ids: Sequence[str]) -> Mapping[str, RawIssue]: ...

    def fetch_comment_page(self, issue_node_id: str, cursor: str) -> Page[RawComment]: ...

    def fetch_closing_page(
        self, issue_node_id: str, cursor: str, *, automatic: bool
    ) -> Page[RawPullRequest]: ...

    def fetch_timeline_page(self, issue_node_id: str, cursor: str) -> Page[RawTimelineEvent]: ...

    def fetch_cross_reference_page(
        self, issue_node_id: str, cursor: str
    ) -> Page[RawCrossReference]: ...

    def fetch_commit_pull_requests(
        self, commit_node_ids: Sequence[str]
    ) -> Mapping[str, Page[RawPullRequest]]: ...

    def fetch_commit_pull_requests_page(
        self, commit_node_id: str, cursor: str
    ) -> Page[RawPullRequest]: ...

    def fetch_pull_request_files(
        self, pull_request_node_ids: Sequence[str]
    ) -> Mapping[str, Page[RawChangedFile]]: ...

    def fetch_pull_request_files_page(
        self, pull_request_node_id: str, cursor: str
    ) -> Page[RawChangedFile]: ...

    def fetch_pull_requests_by_number(
        self, references: Sequence[tuple[str, int]]
    ) -> Mapping[tuple[str, int], RawPullRequest | None]: ...


class GraphQLEvidenceSource:
    """GraphQL reads for evidence, with bounded per-connection page sizes."""

    def __init__(
        self,
        client: EvidenceGraphQLExecutor,
        *,
        comment_page_size: int = 25,
        closing_page_size: int = 2,
        auto_closing_page_size: int = 2,
        timeline_page_size: int = 5,
        cross_reference_page_size: int = 10,
        commit_pr_page_size: int = 10,
        file_page_size: int = 20,
        follow_page_size: int = 100,
    ) -> None:
        for value in (
            comment_page_size,
            closing_page_size,
            auto_closing_page_size,
            timeline_page_size,
            cross_reference_page_size,
            commit_pr_page_size,
            file_page_size,
            follow_page_size,
        ):
            if value < 1 or value > 100:
                raise ValueError("page size must be between 1 and 100")
        self._client = client
        self._comment_page_size = comment_page_size
        self._closing_page_size = closing_page_size
        self._auto_closing_page_size = auto_closing_page_size
        self._timeline_page_size = timeline_page_size
        self._cross_reference_page_size = cross_reference_page_size
        self._commit_pr_page_size = commit_pr_page_size
        self._file_page_size = file_page_size
        self._follow_page_size = follow_page_size

    def fetch_issue_page(self, issue_node_ids: Sequence[str]) -> Mapping[str, RawIssue]:
        if not issue_node_ids:
            return {}
        data = self._client.execute(
            EVIDENCE_ISSUE_BATCH_QUERY,
            {
                "ids": list(issue_node_ids),
                "commentFirst": self._comment_page_size,
                "closingFirst": self._closing_page_size,
                "autoFirst": self._auto_closing_page_size,
                "timelineFirst": self._timeline_page_size,
                "xrefFirst": self._cross_reference_page_size,
            },
        )
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list):
            raise GitHubSchemaError("GitHub schema mismatch: evidence nodes")
        result: dict[str, RawIssue] = {}
        for raw in raw_nodes:
            if not isinstance(raw, dict):
                continue
            if raw.get("__typename") != "Issue":
                continue
            issue = _parse_issue(raw)
            result[issue.node_id] = issue
        return result

    def fetch_comment_page(self, issue_node_id: str, cursor: str) -> Page[RawComment]:
        data = self._client.execute(
            EVIDENCE_COMMENT_PAGE_QUERY,
            {
                "id": issue_node_id,
                "cursor": cursor,
                "pageSize": self._follow_page_size,
            },
        )
        issue = _node_issue(data, "comments")
        issue_author_id = _issue_author_id(issue)
        connection = _object(issue.get("comments"), "comments")
        return _parse_page(
            connection,
            "comments",
            lambda node: _parse_comment(node, issue_author_id),
        )

    def fetch_closing_page(
        self, issue_node_id: str, cursor: str, *, automatic: bool
    ) -> Page[RawPullRequest]:
        data = self._client.execute(
            EVIDENCE_CLOSING_PAGE_QUERY,
            {
                "id": issue_node_id,
                "cursor": cursor,
                "pageSize": self._follow_page_size,
                "includeClosedPrs": True,
                "excludeUserLinked": automatic,
            },
        )
        issue = _node_issue(data, "closedByPullRequestsReferences")
        connection = _object(issue.get("closedByPullRequestsReferences"), "closing")
        return _parse_page(connection, "closing", _parse_pull_request)

    def fetch_timeline_page(self, issue_node_id: str, cursor: str) -> Page[RawTimelineEvent]:
        data = self._client.execute(
            EVIDENCE_TIMELINE_PAGE_QUERY,
            {
                "id": issue_node_id,
                "cursor": cursor,
                "pageSize": self._follow_page_size,
            },
        )
        issue = _node_issue(data, "timelineItems")
        connection = _object(issue.get("timelineItems"), "timeline")
        return _parse_page(connection, "timeline", _parse_timeline_event)

    def fetch_cross_reference_page(
        self, issue_node_id: str, cursor: str
    ) -> Page[RawCrossReference]:
        data = self._client.execute(
            EVIDENCE_XREF_PAGE_QUERY,
            {
                "id": issue_node_id,
                "cursor": cursor,
                "pageSize": self._follow_page_size,
            },
        )
        issue = _node_issue(data, "timelineItems")
        connection = _object(issue.get("timelineItems"), "crossReferences")
        return _parse_page(connection, "crossReferences", _parse_cross_reference)

    def fetch_commit_pull_requests(
        self, commit_node_ids: Sequence[str]
    ) -> Mapping[str, Page[RawPullRequest]]:
        if not commit_node_ids:
            return {}
        data = self._client.execute(
            EVIDENCE_COMMIT_PRS_QUERY,
            {"ids": list(commit_node_ids), "pageSize": self._commit_pr_page_size},
        )
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list):
            raise GitHubSchemaError("GitHub schema mismatch: commit nodes")
        result: dict[str, Page[RawPullRequest]] = {}
        for raw in raw_nodes:
            if not isinstance(raw, dict) or raw.get("__typename") != "Commit":
                continue
            commit_id = _string(raw, "id", "commit.id")
            connection = _object(raw.get("associatedPullRequests"), "commit.associatedPullRequests")
            result[commit_id] = _parse_page(
                connection, "commit.associatedPullRequests", _parse_pull_request
            )
        return result

    def fetch_commit_pull_requests_page(
        self, commit_node_id: str, cursor: str
    ) -> Page[RawPullRequest]:
        data = self._client.execute(
            EVIDENCE_COMMIT_PRS_PAGE_QUERY,
            {
                "id": commit_node_id,
                "cursor": cursor,
                "pageSize": self._follow_page_size,
            },
        )
        node = _node_of_type(data, "Commit", "commit")
        connection = _object(node.get("associatedPullRequests"), "commit.associatedPullRequests")
        return _parse_page(connection, "commit.associatedPullRequests", _parse_pull_request)

    def fetch_pull_request_files(
        self, pull_request_node_ids: Sequence[str]
    ) -> Mapping[str, Page[RawChangedFile]]:
        if not pull_request_node_ids:
            return {}
        data = self._client.execute(
            EVIDENCE_PR_FILES_QUERY,
            {"ids": list(pull_request_node_ids), "pageSize": self._file_page_size},
        )
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list):
            raise GitHubSchemaError("GitHub schema mismatch: pull request nodes")
        result: dict[str, Page[RawChangedFile]] = {}
        for raw in raw_nodes:
            if not isinstance(raw, dict) or raw.get("__typename") != "PullRequest":
                continue
            node_id = _string(raw, "id", "pullRequest.id")
            connection = _object(raw.get("files"), "pullRequest.files")
            result[node_id] = _parse_page(connection, "pullRequest.files", _parse_changed_file)
        return result

    def fetch_pull_request_files_page(
        self, pull_request_node_id: str, cursor: str
    ) -> Page[RawChangedFile]:
        data = self._client.execute(
            EVIDENCE_PR_FILES_PAGE_QUERY,
            {
                "id": pull_request_node_id,
                "cursor": cursor,
                "pageSize": self._follow_page_size,
            },
        )
        node = _node_of_type(data, "PullRequest", "pull request")
        connection = _object(node.get("files"), "pullRequest.files")
        return _parse_page(connection, "pullRequest.files", _parse_changed_file)

    def fetch_pull_requests_by_number(
        self, references: Sequence[tuple[str, int]]
    ) -> Mapping[tuple[str, int], RawPullRequest | None]:
        """Resolve repository/number pairs mentioned in comment text."""

        unique = sorted(set(references))
        result: dict[tuple[str, int], RawPullRequest | None] = {}
        by_repository: dict[str, list[int]] = {}
        for repository, number in unique:
            by_repository.setdefault(repository, []).append(number)
        for repository, numbers in by_repository.items():
            if "/" not in repository:
                continue
            owner, name = repository.split("/", 1)
            for offset in range(0, len(numbers), 100):
                chunk = numbers[offset : offset + 100]
                result.update(self._lookup_number_chunk(owner, name, repository, chunk))
        return result

    def _lookup_number_chunk(
        self,
        owner: str,
        name: str,
        repository: str,
        numbers: Sequence[int],
    ) -> dict[tuple[str, int], RawPullRequest | None]:
        """Resolve numbers, splitting only when GitHub reports a missing node.

        ``issueOrPullRequest`` returns an Issue for issue numbers.  A number
        that is not found is a GraphQL error, so a bad reference must not
        discard the good references in the same request.
        """

        aliases = [(f"p{index}", number) for index, number in enumerate(numbers)]
        query = evidence_pr_lookup_query(aliases)
        try:
            data = self._client.execute(query, {"owner": owner, "name": name})
        except (GraphQLResponseError, RepositoryNotFoundError):
            if len(numbers) == 1:
                return {(repository, numbers[0]): None}
            middle = len(numbers) // 2
            return {
                **self._lookup_number_chunk(owner, name, repository, numbers[:middle]),
                **self._lookup_number_chunk(owner, name, repository, numbers[middle:]),
            }
        result: dict[tuple[str, int], RawPullRequest | None] = {}
        repo_data = data.get("repository")
        if not isinstance(repo_data, dict):
            return {(repository, number): None for number in numbers}
        for alias, number in aliases:
            raw = repo_data.get(alias)
            if raw is None:
                result[(repository, number)] = None
            elif isinstance(raw, dict):
                if raw.get("__typename") != "PullRequest":
                    result[(repository, number)] = None
                    continue
                parsed = _parse_pull_request(raw)
                if parsed.repository == repository and parsed.number == number:
                    result[(repository, number)] = parsed
                else:
                    result[(repository, number)] = None
            else:
                raise GitHubSchemaError("GitHub schema mismatch: pullRequest lookup")
        return result


def _parse_issue(raw: dict[str, Any]) -> RawIssue:
    node_id = _string(raw, "id", "issue.id")
    author = raw.get("author")
    issue_author_id: str | None = None
    if isinstance(author, dict):
        candidate = author.get("id")
        if isinstance(candidate, str):
            issue_author_id = candidate
    comments = _parse_page(
        _object(raw.get("comments"), "issue.comments"),
        "issue.comments",
        lambda node: _parse_comment(node, issue_author_id),
    )
    return RawIssue(
        node_id=node_id,
        number=_integer(raw, "number", "issue.number"),
        url=_string(raw, "url", "issue.url"),
        state=_string(raw, "state", "issue.state"),
        state_reason=_optional_string(raw, "stateReason", "issue.stateReason"),
        updated_at=_datetime(raw, "updatedAt", "issue.updatedAt"),
        comments=comments,
        closing=_parse_page(
            _object(raw.get("closingAll"), "issue.closingAll"),
            "issue.closingAll",
            _parse_pull_request,
        ),
        closing_auto=_parse_page(
            _object(raw.get("closingAuto"), "issue.closingAuto"),
            "issue.closingAuto",
            _parse_pull_request,
        ),
        timeline=_parse_page(
            _object(raw.get("timeline"), "issue.timeline"),
            "issue.timeline",
            _parse_timeline_event,
        ),
        cross_references=_parse_page(
            _object(raw.get("crossReferences"), "issue.crossReferences"),
            "issue.crossReferences",
            _parse_cross_reference,
        ),
    )


def _parse_page(
    connection: dict[str, Any],
    path: str,
    parser: Callable[[dict[str, Any]], Any],
) -> Page[Any]:
    nodes = connection.get("nodes")
    if not isinstance(nodes, list):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}.nodes")
    items: list[Any] = []
    for node in nodes:
        if node is None:
            continue
        if not isinstance(node, dict):
            raise GitHubSchemaError(f"GitHub schema mismatch: {path}.node")
        parsed = parser(node)
        if parsed is not None:
            items.append(parsed)
    page_info = _object(connection.get("pageInfo"), f"{path}.pageInfo")
    end_cursor = page_info.get("endCursor")
    if end_cursor is not None and not isinstance(end_cursor, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}.pageInfo.endCursor")
    has_next = page_info.get("hasNextPage")
    if not isinstance(has_next, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}.pageInfo.hasNextPage")
    total = connection.get("totalCount")
    if total is not None and (not isinstance(total, int) or isinstance(total, bool)):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}.totalCount")
    return Page(
        nodes=tuple(items),
        page_info=PageInfo(has_next_page=has_next, end_cursor=end_cursor),
        total_count=total,
    )


def _parse_pull_request(raw: dict[str, Any]) -> RawPullRequest:
    state = _string(raw, "state", "pullRequest.state")
    if state not in {"OPEN", "CLOSED", "MERGED"}:
        raise GitHubSchemaError("GitHub schema mismatch: pullRequest.state")
    repository = _object(raw.get("repository"), "pullRequest.repository")
    return RawPullRequest(
        node_id=_string(raw, "id", "pullRequest.id"),
        repository=_string(repository, "nameWithOwner", "pullRequest.repository.nameWithOwner"),
        number=_integer(raw, "number", "pullRequest.number"),
        title=_string(raw, "title", "pullRequest.title"),
        state=state,
        url=_string(raw, "url", "pullRequest.url"),
        created_at=_datetime(raw, "createdAt", "pullRequest.createdAt"),
        closed_at=_optional_datetime(raw, "closedAt", "pullRequest.closedAt"),
        merged_at=_optional_datetime(raw, "mergedAt", "pullRequest.mergedAt"),
    )


def _parse_changed_file(raw: dict[str, Any]) -> RawChangedFile:
    return RawChangedFile(
        path=_string(raw, "path", "changedFile.path"),
        change_type=_string(raw, "changeType", "changedFile.changeType"),
        additions=_integer(raw, "additions", "changedFile.additions"),
        deletions=_integer(raw, "deletions", "changedFile.deletions"),
    )


def _parse_comment(raw: dict[str, Any], issue_author_id: str | None) -> RawComment:
    if raw.get("__typename", "IssueComment") != "IssueComment":
        raise GitHubSchemaError("GitHub schema mismatch: comment type")
    author = raw.get("author")
    author_kind: str
    author_id: str | None = None
    if author is None:
        author_kind = "deleted"
    elif isinstance(author, dict):
        typename = author.get("__typename")
        author_kind = "bot" if typename == "Bot" else "user"
        candidate = author.get("id")
        if isinstance(candidate, str):
            author_id = candidate
    else:
        raise GitHubSchemaError("GitHub schema mismatch: comment.author")
    return RawComment(
        node_id=_string(raw, "id", "comment.id"),
        url=_string(raw, "url", "comment.url"),
        body=_string(raw, "body", "comment.body"),
        author_association=_optional_string(raw, "authorAssociation", "comment.association")
        or "NONE",
        author_kind=author_kind,
        is_issue_author=issue_author_id is not None and author_id == issue_author_id,
        is_minimized=_boolean(raw, "isMinimized", "comment.isMinimized"),
        minimized_reason=_optional_string(raw, "minimizedReason", "comment.minimizedReason"),
        created_at=_datetime(raw, "createdAt", "comment.createdAt"),
        last_edited_at=_optional_datetime(raw, "lastEditedAt", "comment.lastEditedAt"),
    )


def _parse_timeline_event(raw: dict[str, Any]) -> RawTimelineEvent | None:
    typename = raw.get("__typename")
    if typename == "ReopenedEvent":
        return RawTimelineEvent(
            node_id=_string(raw, "id", "timeline.id"),
            kind="reopened",
            created_at=_datetime(raw, "createdAt", "timeline.createdAt"),
        )
    if typename != "ClosedEvent":
        return None
    closer = raw.get("closer")
    closing_pr: RawPullRequest | None = None
    commit_id: str | None = None
    if isinstance(closer, dict):
        closer_type = closer.get("__typename")
        if closer_type == "PullRequest":
            closing_pr = _parse_pull_request(closer)
        elif closer_type == "Commit":
            commit_id = _string(closer, "id", "timeline.closer.id")
    return RawTimelineEvent(
        node_id=_string(raw, "id", "timeline.id"),
        kind="closed",
        created_at=_datetime(raw, "createdAt", "timeline.createdAt"),
        state_reason=_optional_string(raw, "stateReason", "timeline.stateReason"),
        closing_pr=closing_pr,
        closing_commit_id=commit_id,
    )


def _parse_cross_reference(raw: dict[str, Any]) -> RawCrossReference | None:
    if raw.get("__typename") != "CrossReferencedEvent":
        return None
    source = raw.get("source")
    pull_request: RawPullRequest | None = None
    if isinstance(source, dict) and source.get("__typename") == "PullRequest":
        pull_request = _parse_pull_request(source)
    if pull_request is None:
        return None
    return RawCrossReference(
        node_id=_string(raw, "id", "xref.id"),
        created_at=_datetime(raw, "createdAt", "xref.createdAt"),
        pull_request=pull_request,
    )


def _node_issue(data: dict[str, Any], path: str) -> dict[str, Any]:
    node = _node_of_type(data, "Issue", path)
    return node


def _node_of_type(data: dict[str, Any], typename: str, path: str) -> dict[str, Any]:
    node = data.get("node")
    if not isinstance(node, dict) or node.get("__typename") != typename:
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}.node")
    return node


def _issue_author_id(issue: dict[str, Any]) -> str | None:
    author = issue.get("author")
    if isinstance(author, dict):
        candidate = author.get("id")
        if isinstance(candidate, str):
            return candidate
    return None


def _object(value: object, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _string(data: dict[str, Any], field: str, path: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _optional_string(data: dict[str, Any], field: str, path: str) -> str | None:
    value = data.get(field)
    if value is not None and not isinstance(value, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _integer(data: dict[str, Any], field: str, path: str) -> int:
    value = data.get(field)
    if not isinstance(value, int) or isinstance(value, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _boolean(data: dict[str, Any], field: str, path: str) -> bool:
    value = data.get(field)
    if not isinstance(value, bool):
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}")
    return value


def _datetime(data: dict[str, Any], field: str, path: str) -> datetime:
    value = _string(data, field, path)
    return _parse_datetime(value, path)


def _optional_datetime(data: dict[str, Any], field: str, path: str) -> datetime | None:
    value = _optional_string(data, field, path)
    return None if value is None else _parse_datetime(value, path)


def _parse_datetime(value: str, path: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GitHubSchemaError(f"GitHub schema mismatch: {path}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed
