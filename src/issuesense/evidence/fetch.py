"""Fetch, classify-preparation and persist resolution evidence.

The service is deliberately idempotent and resumable.  Every issue is
committed in its own transaction; a batch query is only a transport
optimisation.  A network outage stops the run after the last committed issue.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any

from sqlalchemy import delete, func, or_, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.config import parse_repository_slug
from issuesense.errors import (
    AuthenticationError,
    ConfigurationError,
    GitHubFatalError,
    GitHubRequestError,
    GitHubSchemaError,
    GraphQLResponseError,
    IngestBusyError,
    InvalidCursorError,
    IssueSenseError,
    PermissionDeniedError,
    RepositoryNotFoundError,
    RetryLimitError,
)
from issuesense.evidence.rules import (
    clean_comment_text,
    extract_pr_references,
    sanitize_comment_body,
)
from issuesense.github.evidence_models import (
    Page,
    RawChangedFile,
    RawComment,
    RawCrossReference,
    RawIssue,
    RawPullRequest,
    RawTimelineEvent,
)
from issuesense.github.evidence_source import EvidenceSource
from issuesense.models import (
    ChangedFile,
    Issue,
    IssueComment,
    IssueEvidenceState,
    IssuePullRequestLink,
    PullRequest,
    Repository,
)

MAX_FILES_PER_PULL_REQUEST = 100
MAX_PAGES_PER_CONNECTION = 500
OPEN_PR_REFRESH_AFTER = timedelta(hours=24)
OPEN_PR_REFRESH_LIMIT = 100
_TEAM_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}


@dataclass(frozen=True)
class EvidenceFetchResult:
    repository: str
    selected: int
    complete: int
    incomplete: int
    failed: int
    batches: int
    api_points_used: int
    retry_count: int
    duration_seconds: float
    error_types: tuple[tuple[str, int], ...]
    interrupted: bool = False
    interruption_error_type: str | None = None

    @property
    def processed(self) -> int:
        return self.complete + self.incomplete + self.failed

    def as_dict(self) -> dict[str, object]:
        return {
            "repository": self.repository,
            "selected": self.selected,
            "processed": self.processed,
            "complete": self.complete,
            "incomplete": self.incomplete,
            "failed": self.failed,
            "batches": self.batches,
            "api_points_used": self.api_points_used,
            "retry_count": self.retry_count,
            "duration_seconds": round(self.duration_seconds, 3),
            "error_types": dict(self.error_types),
            "interrupted": self.interrupted,
            "interruption_error_type": self.interruption_error_type,
        }


@dataclass(frozen=True)
class _WorkItem:
    issue_id: int
    node_id: str
    number: int
    updated_at: datetime
    state: str
    state_reason: str | None
    url: str


@dataclass(frozen=True)
class _FileSet:
    files: tuple[RawChangedFile, ...]
    total_count: int | None
    complete: bool


@dataclass
class _Expanded:
    raw: RawIssue
    comments: list[RawComment]
    closing: list[RawPullRequest]
    closing_auto: list[RawPullRequest]
    timeline: list[RawTimelineEvent]
    cross_references: list[RawCrossReference]
    closing_all_complete: bool = True
    closing_auto_complete: bool = True
    timeline_complete: bool = True
    commit_pull_requests: dict[str, list[RawPullRequest]] = field(default_factory=dict)
    comment_pull_requests: dict[str, list[RawPullRequest]] = field(default_factory=dict)
    files: dict[str, _FileSet] = field(default_factory=dict)
    comments_total: int | None = None
    complete: bool = True
    links_complete: bool = True
    error_type: str | None = None


@dataclass(frozen=True)
class _LinkSpec:
    pull_request: RawPullRequest
    relation: str
    source: str
    source_key: str
    linked_at: datetime | None
    manually_linked: bool | None


@dataclass(frozen=True)
class _BatchPrefetch:
    files: dict[str, Page[RawChangedFile]] = field(default_factory=dict)
    commit_pull_requests: dict[str, Page[RawPullRequest]] = field(default_factory=dict)
    comment_lookups: dict[tuple[str, int], RawPullRequest | None] = field(default_factory=dict)


def _is_systemic(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            RetryLimitError,
            GitHubFatalError,
            AuthenticationError,
            ConfigurationError,
            IngestBusyError,
        ),
    )


def _exception_error_type(exc: BaseException) -> str:
    if isinstance(exc, GraphQLResponseError):
        return exc.error_type
    if isinstance(exc, RetryLimitError):
        return "retry_exhausted"
    if isinstance(exc, InvalidCursorError):
        return "invalid_cursor"
    if isinstance(exc, AuthenticationError):
        return "authentication_error"
    if isinstance(exc, PermissionDeniedError):
        return "permission_denied"
    if isinstance(exc, RepositoryNotFoundError):
        return "repository_not_found"
    if isinstance(exc, GitHubSchemaError):
        return "schema_error"
    if isinstance(exc, GitHubRequestError):
        return "request_error"
    if isinstance(exc, GitHubFatalError):
        return "github_fatal"
    if isinstance(exc, ConfigurationError):
        return "configuration_error"
    if isinstance(exc, IssueSenseError):
        return type(exc).__name__.lower()
    return type(exc).__name__.lower()


class EvidenceFetchService:
    """Fetch resolution evidence for stored issues of one repository."""

    def __init__(
        self,
        engine: Engine,
        source: EvidenceSource,
        *,
        usage: object | None = None,
        batch_size: int = 75,
        now: Callable[[], datetime] | None = None,
        open_pr_refresh_after: timedelta = OPEN_PR_REFRESH_AFTER,
        open_pr_refresh_limit: int = OPEN_PR_REFRESH_LIMIT,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        if batch_size < 1 or batch_size > 100:
            raise ValueError("batch_size must be between 1 and 100")
        if open_pr_refresh_limit < 1:
            raise ValueError("open_pr_refresh_limit must be positive")
        self._engine = engine
        self._source = source
        self._usage = usage
        self._batch_size = batch_size
        self._now = now or (lambda: datetime.now(UTC))
        self._open_pr_refresh_after = open_pr_refresh_after
        self._open_pr_refresh_limit = open_pr_refresh_limit
        self._progress = progress

    def fetch(
        self,
        repository_slug: str,
        *,
        limit: int | None = None,
        retry_incomplete: bool = False,
        refresh: bool = False,
        refresh_open_prs: bool = True,
    ) -> EvidenceFetchResult:
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        owner, name = parse_repository_slug(repository_slug)
        started = time.monotonic()
        points_before = self._api_points()
        retries_before = self._retry_count()
        with self._repository_lock(repository_slug):
            repository_id, canonical_repository = self._repository(owner, name)
            work = self._work_items(
                repository_id,
                limit=limit,
                retry_incomplete=retry_incomplete,
                refresh=refresh,
                refresh_open_prs=refresh_open_prs,
            )
            selected = len(work)
            counts = Counter[str]()
            error_types: Counter[str] = Counter()
            batches = 0
            interrupted = False
            interruption_error_type: str | None = None

            for offset in range(0, selected, self._batch_size):
                if self._progress is not None:
                    self._progress(offset, selected)
                chunk = work[offset : offset + self._batch_size]
                batches += 1
                try:
                    raw_by_id = self._source.fetch_issue_page([item.node_id for item in chunk])
                except Exception as exc:
                    if _is_systemic(exc):
                        interrupted = True
                        interruption_error_type = _exception_error_type(exc)
                        break
                    # A batch-level GraphQL error can belong to one issue.
                    # Isolate each issue with one bounded single-issue query.
                    for item in chunk:
                        outcome, error_type = self._fetch_single(item, canonical_repository)
                        counts[outcome] += 1
                        if error_type is not None:
                            error_types[error_type] += 1
                    continue

                try:
                    prefetch = self._prefetch_batch(
                        [raw_by_id[item.node_id] for item in chunk if item.node_id in raw_by_id],
                        canonical_repository,
                    )
                except Exception as exc:
                    if _is_systemic(exc):
                        interrupted = True
                        interruption_error_type = _exception_error_type(exc)
                        break
                    prefetch = _BatchPrefetch()
                for item in chunk:
                    raw = raw_by_id.get(item.node_id)
                    if raw is None:
                        self._record_failed(item, "node_missing")
                        counts["failed"] += 1
                        error_types["node_missing"] += 1
                        continue
                    try:
                        expanded = self._expand(raw, canonical_repository, prefetch)
                        self._persist(item, expanded)
                    except Exception as exc:
                        if _is_systemic(exc):
                            interrupted = True
                            interruption_error_type = _exception_error_type(exc)
                            break
                        error_type = _exception_error_type(exc)
                        self._record_failed(item, error_type)
                        counts["failed"] += 1
                        error_types[error_type] += 1
                        continue
                    if expanded.complete:
                        counts["complete"] += 1
                    else:
                        counts["incomplete"] += 1
                        if expanded.error_type is not None:
                            error_types[expanded.error_type] += 1
                if interrupted:
                    break

            return EvidenceFetchResult(
                repository=repository_slug,
                selected=selected,
                complete=counts["complete"],
                incomplete=counts["incomplete"],
                failed=counts["failed"],
                batches=batches,
                api_points_used=self._api_points() - points_before,
                retry_count=self._retry_count() - retries_before,
                duration_seconds=time.monotonic() - started,
                error_types=tuple(sorted(error_types.items())),
                interrupted=interrupted,
                interruption_error_type=interruption_error_type,
            )

    def _fetch_single(self, item: _WorkItem, repository: str) -> tuple[str, str | None]:
        try:
            raw_by_id = self._source.fetch_issue_page([item.node_id])
        except Exception as exc:
            if _is_systemic(exc):
                raise
            error_type = _exception_error_type(exc)
            self._record_failed(item, error_type)
            return "failed", error_type
        raw = raw_by_id.get(item.node_id)
        if raw is None:
            self._record_failed(item, "node_missing")
            return "failed", "node_missing"
        try:
            expanded = self._expand(raw, repository, _BatchPrefetch())
            self._persist(item, expanded)
        except Exception as exc:
            if _is_systemic(exc):
                raise
            error_type = _exception_error_type(exc)
            self._record_failed(item, error_type)
            return "failed", error_type
        if expanded.complete:
            return "complete", None
        return "incomplete", expanded.error_type

    def _api_points(self) -> int:
        value = getattr(self._usage, "api_points_used", 0) if self._usage is not None else 0
        return int(value) if isinstance(value, int) else 0

    def _retry_count(self) -> int:
        value = getattr(self._usage, "retry_count", 0) if self._usage is not None else 0
        return int(value) if isinstance(value, int) else 0

    @contextmanager
    def _repository_lock(self, repository_slug: str) -> Iterator[None]:
        digest = hashlib.sha256(f"issuesense:{repository_slug.lower()}".encode()).digest()
        lock_key = int.from_bytes(digest[:8], "big", signed=True)
        with self._engine.connect() as connection:
            connection = connection.execution_options(isolation_level="AUTOCOMMIT")
            acquired: object = connection.execute(
                text("SELECT pg_try_advisory_lock(:key)"),
                {"key": lock_key},
            ).scalar_one()
            if not acquired:
                raise IngestBusyError(
                    "Another ingestion or evidence process already holds this repository lock"
                )
            try:
                yield
            finally:
                connection.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": lock_key},
                )

    def _repository(self, owner: str, name: str) -> tuple[int, str]:
        with Session(self._engine) as session:
            row = session.execute(
                select(Repository.id, Repository.owner, Repository.name).where(
                    Repository.owner == owner, Repository.name == name
                )
            ).one_or_none()
            if row is None:
                raise ConfigurationError("Repository is not stored")
            return int(row[0]), f"{row[1]}/{row[2]}"

    def _work_items(
        self,
        repository_id: int,
        *,
        limit: int | None,
        retry_incomplete: bool,
        refresh: bool,
        refresh_open_prs: bool,
    ) -> list[_WorkItem]:
        issue_columns = (
            Issue.id,
            Issue.node_id,
            Issue.number,
            Issue.updated_at,
            Issue.state,
            Issue.state_reason,
            Issue.url,
        )
        statement = (
            select(*issue_columns)
            .outerjoin(IssueEvidenceState, IssueEvidenceState.issue_id == Issue.id)
            .where(Issue.repository_id == repository_id)
            .order_by(Issue.number)
        )
        if not refresh:
            conditions = [
                IssueEvidenceState.issue_id.is_(None),
                IssueEvidenceState.status == "failed",
                Issue.updated_at > IssueEvidenceState.issue_updated_at,
            ]
            if retry_incomplete:
                conditions.append(IssueEvidenceState.status == "incomplete")
            statement = statement.where(or_(*conditions))
        with Session(self._engine) as session:
            rows = session.execute(statement).all()
            work = [_work_item(row) for row in rows]
            if not refresh and refresh_open_prs:
                cutoff = self._now() - self._open_pr_refresh_after
                candidate_ids = (
                    session.execute(
                        select(Issue.id)
                        .join(
                            IssuePullRequestLink,
                            IssuePullRequestLink.issue_id == Issue.id,
                        )
                        .join(
                            PullRequest,
                            PullRequest.id == IssuePullRequestLink.pull_request_id,
                        )
                        .join(
                            IssueEvidenceState,
                            IssueEvidenceState.issue_id == Issue.id,
                        )
                        .where(
                            Issue.repository_id == repository_id,
                            IssueEvidenceState.status == "complete",
                            PullRequest.state == "OPEN",
                            PullRequest.last_seen_at < cutoff,
                        )
                        .group_by(Issue.id)
                        .order_by(func.min(PullRequest.last_seen_at), Issue.id)
                        .limit(self._open_pr_refresh_limit)
                    )
                    .scalars()
                    .all()
                )
                known = {item.issue_id for item in work}
                missing_ids = [
                    int(issue_id) for issue_id in candidate_ids if int(issue_id) not in known
                ]
                if missing_ids:
                    extra_rows = session.execute(
                        select(*issue_columns)
                        .where(Issue.id.in_(missing_ids))
                        .order_by(Issue.number)
                    ).all()
                    work.extend(_work_item(row) for row in extra_rows)
        if limit is not None:
            work = work[:limit]
        return work

    def _prefetch_batch(self, raw_issues: Sequence[RawIssue], repository: str) -> _BatchPrefetch:
        """Fetch initial follow-up data for the whole batch in a few requests."""

        prefetch = _BatchPrefetch()
        pull_request_ids: set[str] = set()
        commit_ids: set[str] = set()
        for raw in raw_issues:
            for pull_request in raw.closing.nodes:
                pull_request_ids.add(pull_request.node_id)
            for pull_request in raw.closing_auto.nodes:
                pull_request_ids.add(pull_request.node_id)
            for event in raw.timeline.nodes:
                if event.kind != "closed":
                    continue
                if event.closing_pr is not None:
                    pull_request_ids.add(event.closing_pr.node_id)
                if event.closing_commit_id is not None:
                    commit_ids.add(event.closing_commit_id)
        if commit_ids:
            try:
                commit_pages = self._source.fetch_commit_pull_requests(sorted(commit_ids))
            except Exception as exc:
                if _is_systemic(exc):
                    raise
            else:
                prefetch.commit_pull_requests.update(commit_pages)
                for page in commit_pages.values():
                    for pull_request in page.nodes:
                        pull_request_ids.add(pull_request.node_id)
        if pull_request_ids:
            try:
                file_pages = self._source.fetch_pull_request_files(sorted(pull_request_ids))
            except Exception as exc:
                if _is_systemic(exc):
                    raise
            else:
                prefetch.files.update(file_pages)

        reference_pairs: dict[tuple[str, int], tuple[str, int]] = {}
        for raw in raw_issues:
            for comment in raw.comments.nodes:
                if comment.author_kind == "bot" or comment.is_minimized:
                    continue
                if comment.author_association.upper() not in _TEAM_ASSOCIATIONS:
                    continue
                for reference in extract_pr_references(
                    clean_comment_text(comment.body), repository
                ):
                    reference_pairs.setdefault(
                        reference.key, (reference.repository, reference.number)
                    )
        if reference_pairs:
            try:
                lookups = self._source.fetch_pull_requests_by_number(list(reference_pairs.values()))
            except Exception as exc:
                if _is_systemic(exc):
                    raise
            else:
                prefetch.comment_lookups.update(lookups)
        return prefetch

    def _expand(self, raw: RawIssue, repository: str, prefetch: _BatchPrefetch) -> _Expanded:
        expanded = _Expanded(
            raw=raw,
            comments=list(raw.comments.nodes),
            closing=list(raw.closing.nodes),
            closing_auto=list(raw.closing_auto.nodes),
            timeline=list(raw.timeline.nodes),
            cross_references=list(raw.cross_references.nodes),
            comments_total=raw.comments.total_count,
        )

        expanded.comments, ok = self._collect_pages(
            raw.comments,
            lambda cursor: self._source.fetch_comment_page(raw.node_id, cursor),
            expanded,
            link=False,
        )
        expanded.closing, expanded.closing_all_complete = self._collect_pages(
            raw.closing,
            lambda cursor: self._source.fetch_closing_page(raw.node_id, cursor, automatic=False),
            expanded,
            link=True,
        )
        expanded.closing_auto, expanded.closing_auto_complete = self._collect_pages(
            raw.closing_auto,
            lambda cursor: self._source.fetch_closing_page(raw.node_id, cursor, automatic=True),
            expanded,
            link=True,
        )
        expanded.timeline, expanded.timeline_complete = self._collect_pages(
            raw.timeline,
            lambda cursor: self._source.fetch_timeline_page(raw.node_id, cursor),
            expanded,
            link=True,
        )
        expanded.cross_references, _ = self._collect_pages(
            raw.cross_references,
            lambda cursor: self._source.fetch_cross_reference_page(raw.node_id, cursor),
            expanded,
            link=True,
        )
        del ok

        self._expand_commit_pull_requests(expanded, prefetch)
        self._expand_comment_pull_requests(expanded, repository, prefetch)
        self._expand_changed_files(expanded, prefetch)
        return expanded

    def _mark_incomplete(self, expanded: _Expanded, error_type: str, *, link: bool) -> None:
        expanded.complete = False
        if expanded.error_type is None:
            expanded.error_type = error_type
        if link:
            expanded.links_complete = False

    def _collect_pages[T](
        self,
        initial: Page[T],
        fetch_more: Callable[[str], Page[T]],
        expanded: _Expanded,
        *,
        link: bool,
    ) -> tuple[list[T], bool]:
        nodes = list(initial.nodes)
        page = initial
        seen: set[str] = set()
        pages = 1
        complete = True
        while page.page_info.has_next_page:
            cursor = page.page_info.end_cursor
            if cursor is None or cursor in seen or pages >= MAX_PAGES_PER_CONNECTION:
                self._mark_incomplete(expanded, "pagination_limit", link=link)
                complete = False
                break
            seen.add(cursor)
            pages += 1
            try:
                page = fetch_more(cursor)
            except Exception as exc:
                if _is_systemic(exc):
                    raise
                self._mark_incomplete(expanded, _exception_error_type(exc), link=link)
                complete = False
                break
            nodes.extend(page.nodes)
        return nodes, complete

    def _expand_commit_pull_requests(self, expanded: _Expanded, prefetch: _BatchPrefetch) -> None:
        commit_ids = sorted(
            {
                event.closing_commit_id
                for event in expanded.timeline
                if event.kind == "closed" and event.closing_commit_id is not None
            }
        )
        if not commit_ids:
            return
        pages = dict(prefetch.commit_pull_requests)
        missing = [commit_id for commit_id in commit_ids if commit_id not in pages]
        if missing:
            try:
                pages.update(self._source.fetch_commit_pull_requests(missing))
            except Exception as exc:
                if _is_systemic(exc):
                    raise
                self._mark_incomplete(expanded, _exception_error_type(exc), link=True)
                return
        for commit_id in commit_ids:
            page = pages.get(commit_id)
            if page is None:
                self._mark_incomplete(expanded, "missing_commit", link=True)
                continue
            nodes, ok = self._collect_pages(
                page,
                partial(self._source.fetch_commit_pull_requests_page, commit_id),
                expanded,
                link=True,
            )
            expanded.commit_pull_requests[commit_id] = nodes
            del ok

    def _expand_comment_pull_requests(
        self, expanded: _Expanded, repository: str, prefetch: _BatchPrefetch
    ) -> None:
        candidates: dict[tuple[str, int], tuple[str, int]] = {}
        for comment in expanded.comments:
            if comment.author_kind == "bot" or comment.is_minimized:
                continue
            if comment.author_association.upper() not in _TEAM_ASSOCIATIONS:
                continue
            text_value = clean_comment_text(comment.body)
            for reference in extract_pr_references(text_value, repository):
                candidates.setdefault(reference.key, (reference.repository, reference.number))
        if not candidates:
            return
        lookup = {
            key: value for key, value in prefetch.comment_lookups.items() if key in candidates
        }
        missing = [pair for key, pair in candidates.items() if key not in lookup]
        if missing:
            try:
                lookup.update(self._source.fetch_pull_requests_by_number(missing))
            except Exception as exc:
                if _is_systemic(exc):
                    raise
                self._mark_incomplete(expanded, _exception_error_type(exc), link=True)
                return
        for comment in expanded.comments:
            if comment.author_kind == "bot" or comment.is_minimized:
                continue
            if comment.author_association.upper() not in _TEAM_ASSOCIATIONS:
                continue
            found: list[RawPullRequest] = []
            for reference in extract_pr_references(clean_comment_text(comment.body), repository):
                pull_request = lookup.get((reference.repository, reference.number))
                if pull_request is not None:
                    found.append(pull_request)
            if found:
                expanded.comment_pull_requests[comment.node_id] = found

    def _expand_changed_files(self, expanded: _Expanded, prefetch: _BatchPrefetch) -> None:
        closing_pull_requests: dict[str, RawPullRequest] = {}
        for pull_request in expanded.closing:
            closing_pull_requests[pull_request.node_id] = pull_request
        for pull_request in expanded.closing_auto:
            closing_pull_requests[pull_request.node_id] = pull_request
        for event in expanded.timeline:
            if event.kind != "closed":
                continue
            if event.closing_pr is not None:
                closing_pull_requests[event.closing_pr.node_id] = event.closing_pr
            if event.closing_commit_id is not None:
                for pull_request in expanded.commit_pull_requests.get(event.closing_commit_id, []):
                    closing_pull_requests[pull_request.node_id] = pull_request
        if not closing_pull_requests:
            return
        identifiers = sorted(closing_pull_requests)
        pages = {
            identifier: prefetch.files[identifier]
            for identifier in identifiers
            if identifier in prefetch.files
        }
        missing = [identifier for identifier in identifiers if identifier not in pages]
        if missing:
            try:
                pages.update(self._source.fetch_pull_request_files(missing))
            except Exception as exc:
                if _is_systemic(exc):
                    raise
                self._mark_incomplete(expanded, _exception_error_type(exc), link=False)
                return
        for pull_request_id in identifiers:
            page = pages.get(pull_request_id)
            if page is None:
                self._mark_incomplete(expanded, "missing_pull_request", link=False)
                continue
            nodes = list(page.nodes)
            total = page.total_count
            seen: set[str] = set()
            complete = True
            pages_seen = 1
            while len(nodes) < MAX_FILES_PER_PULL_REQUEST and page.page_info.has_next_page:
                cursor = page.page_info.end_cursor
                if cursor is None or cursor in seen or pages_seen >= MAX_PAGES_PER_CONNECTION:
                    self._mark_incomplete(expanded, "pagination_limit", link=False)
                    complete = False
                    break
                seen.add(cursor)
                pages_seen += 1
                try:
                    page = self._source.fetch_pull_request_files_page(pull_request_id, cursor)
                except Exception as exc:
                    if _is_systemic(exc):
                        raise
                    self._mark_incomplete(expanded, _exception_error_type(exc), link=False)
                    complete = False
                    break
                nodes.extend(page.nodes)
                if page.total_count is not None:
                    total = page.total_count
            files = tuple(nodes[:MAX_FILES_PER_PULL_REQUEST])
            if total is None:
                all_files = complete and not page.page_info.has_next_page and len(nodes) <= 100
            else:
                all_files = complete and len(files) == total and not page.page_info.has_next_page
            expanded.files[pull_request_id] = _FileSet(
                files=files,
                total_count=total,
                complete=all_files,
            )
            if not all_files and total is not None and total <= MAX_FILES_PER_PULL_REQUEST:
                self._mark_incomplete(expanded, "files_incomplete", link=False)

    def _persist(self, item: _WorkItem, expanded: _Expanded) -> None:
        now = self._now()
        with Session(self._engine) as session, session.begin():
            self._persist_in_session(session, item, expanded, now)

    def _persist_in_session(
        self,
        session: Session,
        item: _WorkItem,
        expanded: _Expanded,
        now: datetime,
    ) -> None:
        raw = expanded.raw
        pull_requests: dict[str, RawPullRequest] = {}

        def add_pull_request(pull_request: RawPullRequest) -> None:
            pull_requests[pull_request.node_id] = pull_request

        for pull_request in expanded.closing:
            add_pull_request(pull_request)
        for pull_request in expanded.closing_auto:
            add_pull_request(pull_request)
        for event in expanded.timeline:
            if event.closing_pr is not None:
                add_pull_request(event.closing_pr)
                if event.closing_commit_id is not None:
                    for pull_request in expanded.commit_pull_requests.get(
                        event.closing_commit_id, []
                    ):
                        add_pull_request(pull_request)
            elif event.closing_commit_id is not None:
                for pull_request in expanded.commit_pull_requests.get(event.closing_commit_id, []):
                    add_pull_request(pull_request)
        for cross_reference in expanded.cross_references:
            if cross_reference.pull_request is not None:
                add_pull_request(cross_reference.pull_request)
        for references in expanded.comment_pull_requests.values():
            for pull_request in references:
                add_pull_request(pull_request)

        existing_pull_requests = {
            row.node_id: row
            for row in session.scalars(
                select(PullRequest).where(PullRequest.node_id.in_(sorted(pull_requests)))
            )
        }
        for node_id, raw_pull_request in pull_requests.items():
            row = existing_pull_requests.get(node_id)
            if row is None:
                row = PullRequest(
                    node_id=node_id,
                    repository_full_name=raw_pull_request.repository,
                    number=raw_pull_request.number,
                    title=raw_pull_request.title,
                    state=raw_pull_request.state,
                    url=raw_pull_request.url,
                    created_at=raw_pull_request.created_at,
                    closed_at=raw_pull_request.closed_at,
                    merged_at=raw_pull_request.merged_at,
                    changed_file_count=None,
                    files_complete=False,
                    last_seen_at=now,
                )
                session.add(row)
            else:
                row.repository_full_name = raw_pull_request.repository
                row.number = raw_pull_request.number
                row.title = raw_pull_request.title
                row.state = raw_pull_request.state
                row.url = raw_pull_request.url
                row.created_at = raw_pull_request.created_at
                row.closed_at = raw_pull_request.closed_at
                row.merged_at = raw_pull_request.merged_at
                row.last_seen_at = now
            files = expanded.files.get(node_id)
            if files is not None:
                row.changed_file_count = files.total_count
                row.files_complete = files.complete
        session.flush()
        pull_request_rows = {
            row.node_id: row
            for row in session.scalars(
                select(PullRequest).where(PullRequest.node_id.in_(sorted(pull_requests)))
            )
        }

        if expanded.complete:
            file_pull_request_ids = [
                pull_request_rows[node_id].id
                for node_id in expanded.files
                if node_id in pull_request_rows
            ]
            if file_pull_request_ids:
                session.execute(
                    delete(ChangedFile).where(
                        ChangedFile.pull_request_id.in_(file_pull_request_ids)
                    )
                )
            for node_id, file_set in expanded.files.items():
                row = pull_request_rows.get(node_id)
                if row is None:
                    continue
                for changed_file in file_set.files:
                    session.add(
                        ChangedFile(
                            pull_request_id=row.id,
                            path=changed_file.path,
                            change_type=changed_file.change_type,
                            additions=changed_file.additions,
                            deletions=changed_file.deletions,
                        )
                    )

        self._persist_comments(session, item, expanded, now)
        self._persist_links(session, item, expanded, pull_request_rows, now)
        self._persist_state(session, item, expanded, now)
        del raw

    def _persist_comments(
        self,
        session: Session,
        item: _WorkItem,
        expanded: _Expanded,
        now: datetime,
    ) -> None:
        existing = {
            row.node_id: row
            for row in session.scalars(
                select(IssueComment).where(IssueComment.issue_id == item.issue_id)
            )
        }
        seen: set[str] = set()
        for comment in expanded.comments:
            seen.add(comment.node_id)
            stored_body = sanitize_comment_body(comment.body)
            row = existing.get(comment.node_id)
            if row is None:
                row = IssueComment(
                    issue_id=item.issue_id,
                    node_id=comment.node_id,
                    url=comment.url,
                    body=stored_body,
                    author_association=comment.author_association,
                    author_kind=comment.author_kind,
                    is_issue_author=comment.is_issue_author,
                    is_minimized=comment.is_minimized,
                    minimized_reason=comment.minimized_reason,
                    created_at=comment.created_at,
                    last_edited_at=comment.last_edited_at,
                    last_seen_at=now,
                )
                session.add(row)
            else:
                row.url = comment.url
                row.body = stored_body
                row.author_association = comment.author_association
                row.author_kind = comment.author_kind
                row.is_issue_author = comment.is_issue_author
                row.is_minimized = comment.is_minimized
                row.minimized_reason = comment.minimized_reason
                row.created_at = comment.created_at
                row.last_edited_at = comment.last_edited_at
                row.last_seen_at = now
        if expanded.complete:
            for node_id, row in existing.items():
                if node_id not in seen:
                    session.delete(row)

    def _persist_links(
        self,
        session: Session,
        item: _WorkItem,
        expanded: _Expanded,
        pull_request_rows: dict[str, PullRequest],
        now: datetime,
    ) -> None:
        all_ids = {pull_request.node_id for pull_request in expanded.closing}
        auto_ids = {pull_request.node_id for pull_request in expanded.closing_auto}
        specs: dict[tuple[str, str, str], _LinkSpec] = {}

        def add(spec: _LinkSpec) -> None:
            specs.setdefault((spec.pull_request.node_id, spec.source, spec.source_key), spec)

        for pull_request in expanded.closing:
            manually: bool | None = None
            if expanded.closing_all_complete and expanded.closing_auto_complete:
                manually = pull_request.node_id not in auto_ids
            add(
                _LinkSpec(
                    pull_request=pull_request,
                    relation="closing",
                    source="closing_reference",
                    source_key="all",
                    linked_at=pull_request.merged_at,
                    manually_linked=manually,
                )
            )
        for pull_request in expanded.closing_auto:
            if pull_request.node_id in all_ids:
                continue
            add(
                _LinkSpec(
                    pull_request=pull_request,
                    relation="closing",
                    source="closing_reference",
                    source_key="auto",
                    linked_at=pull_request.merged_at,
                    manually_linked=False,
                )
            )
        comments_by_id = {comment.node_id: comment for comment in expanded.comments}
        for event in expanded.timeline:
            if event.kind != "closed":
                continue
            if event.closing_pr is not None:
                add(
                    _LinkSpec(
                        pull_request=event.closing_pr,
                        relation="closing",
                        source="closed_event",
                        source_key=event.node_id,
                        linked_at=event.created_at,
                        manually_linked=None,
                    )
                )
            if event.closing_commit_id is not None:
                for pull_request in expanded.commit_pull_requests.get(event.closing_commit_id, []):
                    add(
                        _LinkSpec(
                            pull_request=pull_request,
                            relation="closing",
                            source="closed_event_commit",
                            source_key=event.node_id,
                            linked_at=event.created_at,
                            manually_linked=None,
                        )
                    )
        for cross_reference in expanded.cross_references:
            if cross_reference.pull_request is None:
                continue
            add(
                _LinkSpec(
                    pull_request=cross_reference.pull_request,
                    relation="mentioned",
                    source="cross_reference",
                    source_key=cross_reference.node_id,
                    linked_at=cross_reference.created_at,
                    manually_linked=None,
                )
            )
        for comment_id, references in expanded.comment_pull_requests.items():
            comment = comments_by_id.get(comment_id)
            for pull_request in references:
                add(
                    _LinkSpec(
                        pull_request=pull_request,
                        relation="mentioned",
                        source="comment_text",
                        source_key=comment_id,
                        linked_at=comment.created_at if comment is not None else None,
                        manually_linked=None,
                    )
                )

        existing = {
            (row.pull_request_id, row.source, row.source_key): row
            for row in session.scalars(
                select(IssuePullRequestLink).where(IssuePullRequestLink.issue_id == item.issue_id)
            )
        }
        seen: set[tuple[int, str, str]] = set()
        for (pull_request_node_id, source, source_key), spec in specs.items():
            pull_request_row = pull_request_rows.get(pull_request_node_id)
            if pull_request_row is None:
                continue
            key = (pull_request_row.id, source, source_key)
            seen.add(key)
            row = existing.get(key)
            if row is None:
                session.add(
                    IssuePullRequestLink(
                        issue_id=item.issue_id,
                        pull_request_id=pull_request_row.id,
                        relation=spec.relation,
                        source=spec.source,
                        source_key=spec.source_key,
                        source_url=spec.pull_request.url,
                        manually_linked=spec.manually_linked,
                        linked_at=spec.linked_at,
                        last_seen_at=now,
                    )
                )
            else:
                row.relation = spec.relation
                row.source_url = spec.pull_request.url
                row.manually_linked = spec.manually_linked
                row.linked_at = spec.linked_at
                row.last_seen_at = now
        if expanded.complete:
            for key, row in existing.items():
                if key not in seen:
                    session.delete(row)

    def _persist_state(
        self,
        session: Session,
        item: _WorkItem,
        expanded: _Expanded,
        now: datetime,
    ) -> None:
        state = session.get(IssueEvidenceState, item.issue_id)
        closed_times = [event.created_at for event in expanded.timeline if event.kind == "closed"]
        reopened_times = [
            event.created_at for event in expanded.timeline if event.kind == "reopened"
        ]
        observed_closed = max(closed_times) if closed_times else None
        observed_reopened = max(reopened_times) if reopened_times else None
        if state is None:
            state = IssueEvidenceState(
                issue_id=item.issue_id,
                status="complete" if expanded.complete else "incomplete",
                issue_updated_at=expanded.raw.updated_at,
                fetched_at=now,
                comments_total=expanded.comments_total,
                comments_stored=len(expanded.comments),
                links_complete=expanded.links_complete,
                last_closed_at=observed_closed,
                last_reopened_at=observed_reopened,
                error_type=expanded.error_type,
            )
            session.add(state)
            return
        state.status = "complete" if expanded.complete else "incomplete"
        state.issue_updated_at = expanded.raw.updated_at
        state.fetched_at = now
        if expanded.comments_total is not None:
            state.comments_total = expanded.comments_total
        state.comments_stored = len(expanded.comments)
        state.links_complete = expanded.links_complete
        if expanded.timeline_complete:
            state.last_closed_at = observed_closed
            state.last_reopened_at = observed_reopened
        else:
            state.last_closed_at = _latest(state.last_closed_at, observed_closed)
            state.last_reopened_at = _latest(state.last_reopened_at, observed_reopened)
        state.error_type = expanded.error_type

    def _record_failed(self, item: _WorkItem, error_type: str) -> None:
        now = self._now()
        with Session(self._engine) as session, session.begin():
            state = session.get(IssueEvidenceState, item.issue_id)
            if state is None:
                state = IssueEvidenceState(
                    issue_id=item.issue_id,
                    status="failed",
                    issue_updated_at=item.updated_at,
                    fetched_at=now,
                    comments_total=None,
                    comments_stored=0,
                    links_complete=False,
                    last_closed_at=None,
                    last_reopened_at=None,
                    error_type=error_type,
                )
                session.add(state)
            else:
                state.status = "failed"
                state.issue_updated_at = item.updated_at
                state.fetched_at = now
                state.error_type = error_type


def _latest(first: datetime | None, second: datetime | None) -> datetime | None:
    if first is None:
        return second
    if second is None:
        return first
    return max(first, second)


def _work_item(row: Any) -> _WorkItem:
    return _WorkItem(
        issue_id=int(row[0]),
        node_id=row[1],
        number=int(row[2]),
        updated_at=row[3],
        state=row[4],
        state_reason=row[5],
        url=row[6],
    )
