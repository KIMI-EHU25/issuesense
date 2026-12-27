"""Transactional, resumable GitHub issue ingestion."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.config import Settings, parse_repository_slug
from issuesense.domain import TextField, UpstreamStatus
from issuesense.duplicates import DuplicateLink as DuplicateLinkData
from issuesense.duplicates import build_duplicate_links
from issuesense.errors import (
    AuthenticationError,
    ConfigurationError,
    GitHubFatalError,
    GitHubRequestError,
    GitHubSchemaError,
    GraphQLResponseError,
    IngestBusyError,
    IngestFailedError,
    IngestPausedError,
    InvalidCursorError,
    IssueIsolationError,
    IssueSenseError,
    PermissionDeniedError,
    RepositoryNotFoundError,
    RetryLimitError,
)
from issuesense.github.models import (
    FetchProblem,
    IssueData,
    IssueIdentifierPage,
    IssuePage,
    NodeLookup,
    RepositoryOverview,
)
from issuesense.history import (
    HistoryResult,
    TextVersion,
    build_text_history,
    issue_content_digest,
)
from issuesense.models import DuplicateLink as DuplicateLinkRow
from issuesense.models import (
    Issue,
    IssueTextVersion,
    Repository,
    SyncRun,
)
from issuesense.safe_output import error_category

# GitHub's issue connection accepts up to 100 nodes per page.  A larger page
# keeps a full scan's request count and rate-limit cost low.
_DEFAULT_PAGE_SIZE = 100


class IssueSource(Protocol):
    def repository_overview(
        self,
        owner: str,
        name: str,
        *,
        since: datetime | None = None,
    ) -> RepositoryOverview: ...

    def fetch_issue_page(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssuePage: ...

    def fetch_issue_identifiers(
        self,
        owner: str,
        name: str,
        *,
        cursor: str | None,
        since: datetime | None = None,
        page_size: int | None = None,
    ) -> IssueIdentifierPage: ...

    def lookup_node(self, node_id: str) -> NodeLookup: ...


class UsageCounter(Protocol):
    retry_count: int
    api_points_used: int


@dataclass(frozen=True)
class IngestResult:
    run_id: int
    mode: str
    status: str
    resumed: bool
    inserted: int
    updated: int
    unchanged: int
    retry_count: int
    api_points_used: int
    upstream_total_start: int | None
    upstream_total_end: int | None
    watermark: datetime | None
    error_count: int
    errors: tuple[tuple[int | None, str], ...]


@dataclass(frozen=True)
class _RunSnapshot:
    id: int
    repository_id: int
    mode: str
    started_at: datetime
    cursor: str | None
    paging_complete: bool
    since_at: datetime | None
    error_list: list[dict[str, object]]
    upstream_total_start: int | None
    upstream_total_end: int | None


class IngestService:
    """Ingest one allow-listed repository with per-page checkpoints."""

    def __init__(
        self,
        engine: Engine,
        source: IssueSource,
        settings: Settings,
        *,
        usage: UsageCounter | None = None,
        page_size: int = _DEFAULT_PAGE_SIZE,
        now: Callable[[], datetime] | None = None,
        restart_on_invalid_cursor: bool = True,
    ) -> None:
        if page_size < 1:
            raise ValueError("page_size must be positive")
        self._engine = engine
        self._source = source
        self._settings = settings
        self._usage = usage
        self._page_size = page_size
        self._now = now or (lambda: datetime.now(UTC))
        self._restart_on_invalid_cursor = restart_on_invalid_cursor
        self._run_id: int | None = None
        self._issue_number: int | None = None

    def ingest(self, repository_slug: str, *, full: bool = False) -> IngestResult:
        self._run_id = None
        self._issue_number = None
        try:
            return self._ingest(repository_slug, full=full)
        except IssueSenseError:
            raise
        except Exception as exc:
            category = _exception_error_type(exc)
        # Raised outside the handler: a database error may quote issue texts, so
        # it must not stay attached to the error that leaves this service.
        raise IngestFailedError(
            repository_slug, category, run_id=self._run_id, issue_number=self._issue_number
        )

    def _ingest(self, repository_slug: str, *, full: bool) -> IngestResult:
        if not self._settings.repository_is_allowed(repository_slug):
            raise ConfigurationError("Repository is not in the configured allow-list")
        owner, name = parse_repository_slug(repository_slug)

        with self._repository_lock(repository_slug):
            try:
                overview = self._source.repository_overview(owner, name)
            except RetryLimitError as exc:
                raise _paused_error() from exc
            canonical_owner, canonical_name = _split_name_with_owner(overview)
            repository_id, watermark = self._ensure_repository(overview)
            requested_mode = "full" if full else "incremental"
            restart_used = False

            while True:
                snapshot, resumed = self._start_or_resume_run(
                    repository_id,
                    watermark=watermark,
                    requested_mode=requested_mode,
                )
                self._run_id = snapshot.id
                try:
                    self._execute_run(
                        snapshot,
                        owner=canonical_owner,
                        name=canonical_name,
                    )
                except RetryLimitError as exc:
                    # Network, 5xx and rate-limit exhaustion is not a failed
                    # run. The committed cursor stays intact for the next
                    # invocation to resume.
                    raise _paused_error(snapshot.id) from exc
                except InvalidCursorError:
                    self._mark_run_failed(snapshot.id, "invalid_cursor")
                    if restart_used or not self._restart_on_invalid_cursor:
                        raise
                    restart_used = True
                    requested_mode = snapshot.mode
                    # The watermark is only moved on success, so an
                    # incremental restart begins at the same prior watermark.
                    continue
                except (
                    AuthenticationError,
                    ConfigurationError,
                    GitHubFatalError,
                    IssueSenseError,
                ) as exc:
                    self._mark_run_failed(snapshot.id, _exception_error_type(exc))
                    raise
                except Exception as exc:
                    self._mark_run_failed(
                        snapshot.id, _exception_error_type(exc), self._issue_number
                    )
                    raise
                return self._result(snapshot.id, resumed)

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
                    "Another ingestion process already holds this repository lock"
                )
            try:
                yield
            finally:
                connection.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": lock_key},
                )

    def _ensure_repository(
        self,
        overview: RepositoryOverview,
    ) -> tuple[int, datetime | None]:
        owner, name = _split_name_with_owner(overview)
        with Session(self._engine) as session, session.begin():
            repository = session.scalar(
                select(Repository).where(Repository.node_id == overview.node_id)
            )
            if repository is None:
                repository = Repository(
                    node_id=overview.node_id,
                    owner=owner,
                    name=name,
                )
                session.add(repository)
            else:
                repository.owner = owner
                repository.name = name
            session.flush()
            repository_id = repository.id
            watermark = repository.last_successful_watermark
        return repository_id, watermark

    def _start_or_resume_run(
        self,
        repository_id: int,
        *,
        watermark: datetime | None,
        requested_mode: str,
    ) -> tuple[_RunSnapshot, bool]:
        with Session(self._engine) as session, session.begin():
            running = session.scalar(
                select(SyncRun)
                .where(
                    SyncRun.repository_id == repository_id,
                    SyncRun.status == "running",
                )
                .order_by(SyncRun.id.desc())
                .limit(1)
            )
            if running is not None:
                return _snapshot(running), True

            if requested_mode == "incremental":
                if watermark is None:
                    raise ConfigurationError(
                        "No successful baseline exists; run ingest with --full first"
                    )
                since_at: datetime | None = watermark - timedelta(
                    seconds=self._settings.incremental_overlap_seconds
                )
            else:
                since_at = None
            run = SyncRun(
                repository_id=repository_id,
                mode=requested_mode,
                started_at=self._now(),
                status="running",
                since_at=since_at,
            )
            session.add(run)
            session.flush()
            return _snapshot(run), False

    def _execute_run(
        self,
        snapshot: _RunSnapshot,
        *,
        owner: str,
        name: str,
    ) -> None:
        self._seed_usage(snapshot)
        if snapshot.paging_complete:
            self._finalize_run(snapshot.id, owner=owner, name=name)
            return

        cursor = snapshot.cursor
        paging_complete: bool = snapshot.paging_complete
        since = snapshot.since_at

        while not paging_complete:
            page, cursor, paging_complete = self._fetch_next_page(
                snapshot.id,
                owner=owner,
                name=name,
                cursor=cursor,
                since=since,
            )
            if page is not None:
                self._persist_page(snapshot.id, page)

        self._finalize_run(snapshot.id, owner=owner, name=name)

    def _fetch_next_page(
        self,
        run_id: int,
        *,
        owner: str,
        name: str,
        cursor: str | None,
        since: datetime | None,
    ) -> tuple[IssuePage | None, str | None, bool]:
        limit = self._page_size
        while True:
            try:
                page = self._source.fetch_issue_page(
                    owner,
                    name,
                    cursor=cursor,
                    since=since,
                    page_size=limit,
                )
            except (GraphQLResponseError, RetryLimitError):
                if limit > 1:
                    limit = max(1, limit // 2)
                    continue
                return self._isolate_page_failure(
                    run_id,
                    owner=owner,
                    name=name,
                    cursor=cursor,
                    since=since,
                )
            return page, page.end_cursor, not page.has_next_page

    def _isolate_page_failure(
        self,
        run_id: int,
        *,
        owner: str,
        name: str,
        cursor: str | None,
        since: datetime | None,
    ) -> tuple[IssuePage | None, str | None, bool]:
        identifiers = self._source.fetch_issue_identifiers(
            owner,
            name,
            cursor=cursor,
            since=since,
            page_size=1,
        )
        if not identifiers.issues:
            raise IssueIsolationError("A failing page could not be isolated to an identified issue")
        try:
            # A short outage can exhaust six page attempts but clear before the
            # lightweight identifier request. Give the single issue one clean
            # attempt before recording a failure.
            retried_page = self._source.fetch_issue_page(
                owner,
                name,
                cursor=cursor,
                since=since,
                page_size=1,
            )
        except RetryLimitError:
            # The retried size-1 page also ran out of retries. If GitHub is
            # reachable for another identifier request, this issue is the
            # persistent problem; record it and move past it. If that query
            # also runs out, the run stays resumable.
            second_identifiers = self._source.fetch_issue_identifiers(
                owner,
                name,
                cursor=cursor,
                since=since,
                page_size=1,
            )
            if not second_identifiers.issues:
                raise IssueIsolationError(
                    "A failing page could not be isolated to an identified issue"
                ) from None
            identifier = second_identifiers.issues[0]
            self._record_failed_issue(
                run_id,
                cursor=second_identifiers.end_cursor,
                paging_complete=not second_identifiers.has_next_page,
                total_count=second_identifiers.total_count,
                issue_number=identifier.number,
                error_type="retry_exhausted",
            )
            return (
                None,
                second_identifiers.end_cursor,
                not second_identifiers.has_next_page,
            )
        except GraphQLResponseError as exc:
            identifier = identifiers.issues[0]
            self._record_failed_issue(
                run_id,
                cursor=identifiers.end_cursor,
                paging_complete=not identifiers.has_next_page,
                total_count=identifiers.total_count,
                issue_number=identifier.number,
                error_type=exc.error_type,
            )
            return None, identifiers.end_cursor, not identifiers.has_next_page
        return retried_page, retried_page.end_cursor, not retried_page.has_next_page

    def _seed_usage(self, snapshot: _RunSnapshot) -> None:
        if self._usage is None:
            return
        with Session(self._engine) as session:
            run = session.get(SyncRun, snapshot.id)
            if run is None:
                return
            self._usage.retry_count += run.retry_count
            self._usage.api_points_used += run.api_points_used

    def _persist_page(self, run_id: int, page: IssuePage) -> None:
        observed_at = self._now()
        with Session(self._engine) as session, session.begin():
            run = session.get(SyncRun, run_id)
            if run is None:
                raise IssueSenseError("Sync run disappeared during ingestion")
            repository = session.get(Repository, run.repository_id)
            if repository is None:
                raise IssueSenseError("Repository disappeared during ingestion")
            if page.repository_node_id != repository.node_id:
                raise GitHubSchemaError("GitHub schema mismatch: repository node ID changed")

            inserted = 0
            updated = 0
            unchanged = 0
            for issue in page.issues:
                self._issue_number = issue.number
                outcome = self._persist_issue(session, repository.id, issue, observed_at)
                session.flush()  # so that an error belongs to this issue, not to the next
                if outcome == "inserted":
                    inserted += 1
                elif outcome == "updated":
                    updated += 1
                else:
                    unchanged += 1
            self._issue_number = None

            run.inserted_count += inserted
            run.updated_count += updated
            run.unchanged_count += unchanged
            run.cursor = page.end_cursor
            run.paging_complete = not page.has_next_page
            if run.upstream_total_start is None:
                run.upstream_total_start = page.total_count
            run.upstream_total_end = page.total_count
            problems = _fetch_problems(page.issues)
            run.error_list = _merge_errors(run.error_list, problems)
            self._write_usage(run)

    def _persist_issue(
        self,
        session: Session,
        repository_id: int,
        issue: IssueData,
        observed_at: datetime,
    ) -> str:
        history = build_text_history(issue)
        digest = issue_content_digest(issue)
        details_complete = (
            issue.labels_complete and issue.edits_complete and issue.timeline_complete
        )
        values = _issue_values(
            repository_id,
            issue,
            history,
            digest,
            details_complete,
        )

        row = session.scalar(select(Issue).where(Issue.node_id == issue.node_id))
        if row is None:
            row = Issue(**values, last_seen_at=observed_at)
            session.add(row)
            session.flush()
            self._add_versions(session, row.id, history)
            self._add_links(session, row.id, build_duplicate_links(issue))
            return "inserted"

        changed = False
        for key, value in values.items():
            if getattr(row, key) != value:
                setattr(row, key, value)
                changed = True
        row.last_seen_at = observed_at
        if self._reconcile_versions(session, row.id, history, issue):
            changed = True
        if self._reconcile_links(session, row.id, build_duplicate_links(issue), issue):
            changed = True
        return "updated" if changed else "unchanged"

    @staticmethod
    def _add_versions(
        session: Session,
        issue_id: int,
        history: HistoryResult,
    ) -> None:
        for version in history.versions:
            session.add(_version_row(issue_id, version))

    @staticmethod
    def _add_links(
        session: Session,
        issue_id: int,
        links: Sequence[DuplicateLinkData],
    ) -> None:
        for link in links:
            session.add(_link_row(issue_id, link))

    @staticmethod
    def _reconcile_versions(
        session: Session,
        issue_id: int,
        history: HistoryResult,
        issue: IssueData,
    ) -> bool:
        existing = list(
            session.scalars(
                select(IssueTextVersion).where(IssueTextVersion.issue_id == issue_id)
            ).all()
        )
        by_key = {(row.field, row.version_key): row for row in existing}
        desired_keys: set[tuple[str, str]] = set()
        changed = False
        for version in history.versions:
            key = (version.field.value, version.version_key)
            desired_keys.add(key)
            row = by_key.get(key)
            if row is None:
                session.add(_version_row(issue_id, version))
                changed = True
                continue
            values = _version_values(version)
            for name, value in values.items():
                if getattr(row, name) != value:
                    setattr(row, name, value)
                    changed = True

        for row in existing:
            if (row.field, row.version_key) in desired_keys:
                continue
            if _field_is_authoritative(row.field, issue):
                session.delete(row)
                changed = True
        return changed

    @staticmethod
    def _reconcile_links(
        session: Session,
        issue_id: int,
        links: Sequence[DuplicateLinkData],
        issue: IssueData,
    ) -> bool:
        existing = list(
            session.scalars(
                select(DuplicateLinkRow).where(DuplicateLinkRow.duplicate_issue_id == issue_id)
            ).all()
        )
        by_key = {row.record_key: row for row in existing}
        desired_keys: set[str] = set()
        changed = False
        for link in links:
            desired_keys.add(link.record_key)
            row = by_key.get(link.record_key)
            if row is None:
                session.add(_link_row(issue_id, link))
                changed = True
                continue
            values = _link_values(link)
            for name, value in values.items():
                if getattr(row, name) != value:
                    setattr(row, name, value)
                    changed = True

        for row in existing:
            if row.record_key in desired_keys:
                continue
            if row.record_key == "issue_duplicate_of" or issue.timeline_complete:
                session.delete(row)
                changed = True
            elif row.is_current:
                row.is_current = False
                changed = True
        return changed

    def _record_failed_issue(
        self,
        run_id: int,
        *,
        cursor: str | None,
        paging_complete: bool,
        total_count: int,
        issue_number: int,
        error_type: str,
    ) -> None:
        with Session(self._engine) as session, session.begin():
            run = session.get(SyncRun, run_id)
            if run is None:
                raise IssueSenseError("Sync run disappeared during ingestion")
            run.cursor = cursor
            run.paging_complete = paging_complete
            if run.upstream_total_start is None:
                run.upstream_total_start = total_count
            run.upstream_total_end = total_count
            run.error_list = _merge_errors(
                run.error_list,
                [FetchProblem(issue_number=issue_number, error_type=error_type)],
            )
            self._write_usage(run)

    def _finalize_run(self, run_id: int, *, owner: str, name: str) -> None:
        with Session(self._engine) as session:
            run = session.get(SyncRun, run_id)
            repository = session.get(Repository, run.repository_id) if run else None
            if run is None or repository is None:
                raise IssueSenseError("Sync run disappeared during finalization")
            _run_id = run.id
            repository_id = run.repository_id
            mode = run.mode
            since_at = run.since_at
            started_at = run.started_at
            errors_before = _normalise_errors(run.error_list)
            total_end = run.upstream_total_end
            total_start = run.upstream_total_start

        final_errors = list(errors_before)
        try:
            final_overview = self._source.repository_overview(owner, name, since=since_at)
            final_total: int | None = final_overview.total_count
        except (
            GraphQLResponseError,
            GitHubRequestError,
            GitHubSchemaError,
        ) as exc:
            final_total = total_end
            final_errors = _merge_errors(
                final_errors,
                [FetchProblem(issue_number=None, error_type=_exception_error_type(exc))],
            )

        status_updates: dict[str, str] = {}
        if mode == "full" and not final_errors:
            with Session(self._engine) as session:
                missing = list(
                    session.execute(
                        select(Issue.id, Issue.node_id, Issue.number).where(
                            Issue.repository_id == repository_id,
                            Issue.last_seen_at < started_at,
                        )
                    ).all()
                )
            for _issue_id, node_id, number in missing:
                try:
                    lookup = self._source.lookup_node(str(node_id))
                except (
                    GraphQLResponseError,
                    GitHubRequestError,
                    GitHubSchemaError,
                ) as exc:
                    final_errors = _merge_errors(
                        final_errors,
                        [
                            FetchProblem(
                                issue_number=int(number),
                                error_type=_exception_error_type(exc),
                            )
                        ],
                    )
                    continue
                status_updates[str(node_id)] = _upstream_status(lookup, f"{owner}/{name}")

        with Session(self._engine) as session, session.begin():
            run = session.get(SyncRun, _run_id)
            repository = session.get(Repository, run.repository_id) if run else None
            if run is None or repository is None:
                raise IssueSenseError("Sync run disappeared during finalization")
            if final_total is not None:
                if run.upstream_total_start is None:
                    run.upstream_total_start = final_total
                run.upstream_total_end = final_total
            if total_start is None:
                run.upstream_total_start = run.upstream_total_end
            for node_id, status in status_updates.items():
                issue_row = session.scalar(select(Issue).where(Issue.node_id == node_id))
                if issue_row is not None:
                    issue_row.upstream_status = status
            run.error_list = final_errors
            run.status = "completed" if not final_errors else "completed_with_errors"
            run.finished_at = self._now()
            if run.status == "completed":
                repository.last_successful_watermark = run.started_at
                repository.updated_at = run.finished_at
            self._write_usage(run)

    def _write_usage(self, run: SyncRun) -> None:
        if self._usage is None:
            return
        run.retry_count = self._usage.retry_count
        run.api_points_used = self._usage.api_points_used

    def _mark_run_failed(
        self, run_id: int, error_type: str, issue_number: int | None = None
    ) -> None:
        try:
            with Session(self._engine) as session, session.begin():
                run = session.get(SyncRun, run_id)
                if run is None or run.status != "running":
                    return
                run.status = "failed"
                run.finished_at = self._now()
                run.error_list = _merge_errors(
                    run.error_list,
                    [FetchProblem(issue_number=issue_number, error_type=error_type)],
                )
                self._write_usage(run)
        except Exception:
            # Preserve the original exception; a still-running row is resumable.
            return

    def _result(self, run_id: int, resumed: bool) -> IngestResult:
        with Session(self._engine) as session:
            run = session.get(SyncRun, run_id)
            if run is None:
                raise IssueSenseError("Sync run disappeared before reporting")
            repository = session.get(Repository, run.repository_id)
            errors = tuple(
                (
                    int(entry["issue_number"]) if isinstance(entry["issue_number"], int) else None,
                    str(entry["error_type"]),
                )
                for entry in _normalise_errors(run.error_list)
            )
            return IngestResult(
                run_id=run.id,
                mode=run.mode,
                status=run.status,
                resumed=resumed,
                inserted=run.inserted_count,
                updated=run.updated_count,
                unchanged=run.unchanged_count,
                retry_count=run.retry_count,
                api_points_used=run.api_points_used,
                upstream_total_start=run.upstream_total_start,
                upstream_total_end=run.upstream_total_end,
                watermark=repository.last_successful_watermark if repository else None,
                error_count=len(_normalise_errors(run.error_list)),
                errors=errors,
            )


def _split_name_with_owner(overview: RepositoryOverview) -> tuple[str, str]:
    parts = overview.name_with_owner.split("/", 1)
    if len(parts) != 2 or not all(parts):
        raise GitHubSchemaError("GitHub schema mismatch: repository name")
    return parts[0], parts[1]


def _snapshot(run: SyncRun) -> _RunSnapshot:
    return _RunSnapshot(
        id=run.id,
        repository_id=run.repository_id,
        mode=run.mode,
        started_at=run.started_at,
        cursor=run.cursor,
        paging_complete=run.paging_complete,
        since_at=run.since_at,
        error_list=_normalise_errors(run.error_list),
        upstream_total_start=run.upstream_total_start,
        upstream_total_end=run.upstream_total_end,
    )


def _issue_values(
    repository_id: int,
    issue: IssueData,
    history: HistoryResult,
    digest: str,
    details_complete: bool,
) -> dict[str, object]:
    return {
        "repository_id": repository_id,
        "node_id": issue.node_id,
        "number": issue.number,
        "title": issue.title,
        "body": issue.body,
        "state": issue.state,
        "state_reason": issue.state_reason,
        "labels": list(issue.labels),
        "created_at": issue.created_at,
        "updated_at": issue.updated_at,
        "closed_at": issue.closed_at,
        "last_edited_at": issue.last_edited_at,
        "url": issue.url,
        "title_recovery": history.title_recovery.value,
        "body_recovery": history.body_recovery.value,
        "content_digest": digest,
        "upstream_status": UpstreamStatus.PRESENT.value,
        "details_complete": details_complete,
    }


def _version_values(version: TextVersion) -> dict[str, object]:
    return {
        "valid_from": version.valid_from,
        "text": version.text,
        "source": version.source.value,
        "upstream_event_id": version.upstream_event_id,
        "is_gap": version.is_gap,
        "sequence": version.sequence,
    }


def _version_row(issue_id: int, version: TextVersion) -> IssueTextVersion:
    return IssueTextVersion(
        issue_id=issue_id,
        field=version.field.value,
        version_key=version.version_key,
        **{
            "valid_from": version.valid_from,
            "text": version.text,
            "source": version.source.value,
            "upstream_event_id": version.upstream_event_id,
            "is_gap": version.is_gap,
            "sequence": version.sequence,
        },
    )


def _link_values(link: DuplicateLinkData) -> dict[str, object]:
    return {
        "canonical_node_id": link.canonical_node_id,
        "canonical_number": link.canonical_number,
        "canonical_repository": link.canonical_repository,
        "canonical_created_at": link.canonical_created_at,
        "target_kind": link.target_kind.value,
        "target_typename": link.target_typename,
        "source": link.source.value,
        "evidence_event_id": link.evidence_event_id,
        "marked_at": link.marked_at,
        "removed_at": link.removed_at,
        "removed_event_id": link.removed_event_id,
        "is_current": link.is_current,
        "marker_role": link.marker_role.value,
    }


def _link_row(issue_id: int, link: DuplicateLinkData) -> DuplicateLinkRow:
    return DuplicateLinkRow(
        duplicate_issue_id=issue_id,
        record_key=link.record_key,
        **{
            "canonical_node_id": link.canonical_node_id,
            "canonical_number": link.canonical_number,
            "canonical_repository": link.canonical_repository,
            "canonical_created_at": link.canonical_created_at,
            "target_kind": link.target_kind.value,
            "target_typename": link.target_typename,
            "source": link.source.value,
            "evidence_event_id": link.evidence_event_id,
            "marked_at": link.marked_at,
            "removed_at": link.removed_at,
            "removed_event_id": link.removed_event_id,
            "is_current": link.is_current,
            "marker_role": link.marker_role.value,
        },
    )


def _field_is_authoritative(field: str, issue: IssueData) -> bool:
    if field == TextField.TITLE.value:
        return issue.timeline_complete
    if field == TextField.BODY.value:
        # Even when GitHub caps retained edits, the returned window is the
        # authoritative current window. A newly added edit can push an old
        # entry out; stale rows must be reconciled so they do not linger.
        return issue.edits_complete
    return False


def _fetch_problems(issues: Iterable[IssueData]) -> list[FetchProblem]:
    return [problem for issue in issues for problem in issue.fetch_problems]


def _normalise_errors(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    errors: list[dict[str, object]] = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        number = entry.get("issue_number")
        error_type = entry.get("error_type")
        if (number is None or isinstance(number, int)) and isinstance(error_type, str):
            errors.append({"issue_number": number, "error_type": error_type})
    return errors


def _merge_errors(
    existing: object,
    new: Iterable[FetchProblem],
) -> list[dict[str, object]]:
    errors = _normalise_errors(existing)
    seen = {(entry["issue_number"], entry["error_type"]) for entry in errors}
    for problem in new:
        key = (problem.issue_number, problem.error_type)
        if key not in seen:
            errors.append(
                {
                    "issue_number": problem.issue_number,
                    "error_type": problem.error_type,
                }
            )
            seen.add(key)
    return errors


def _upstream_status(lookup: NodeLookup, repository_name: str) -> str:
    if lookup.kind != "issue":
        return UpstreamStatus.NOT_ACCESSIBLE.value
    if lookup.repository_name == repository_name:
        return UpstreamStatus.PRESENT.value
    if lookup.repository_name is not None:
        return UpstreamStatus.TRANSFERRED.value
    return UpstreamStatus.NOT_ACCESSIBLE.value


def _paused_error(run_id: int | None = None) -> IngestPausedError:
    return IngestPausedError(
        "GitHub is unavailable after retries; run the same ingest command again to resume.",
        run_id,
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
    if isinstance(exc, IssueIsolationError):
        return "issue_isolation_failed"
    if isinstance(exc, IngestBusyError):
        return "ingest_busy"
    if isinstance(exc, ConfigurationError):
        return "configuration_error"
    return error_category(exc)
