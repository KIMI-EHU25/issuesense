"""Human-readable read-only database status for IssueSense."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.models import DuplicateLink, Issue, Repository, SyncRun


@dataclass(frozen=True)
class RunStatus:
    id: int
    mode: str
    status: str
    started_at: datetime
    finished_at: datetime | None
    inserted: int
    updated: int
    unchanged: int
    upstream_total_start: int | None
    upstream_total_end: int | None
    retry_count: int
    api_points_used: int
    error_count: int
    errors: tuple[tuple[int | None, str], ...]


@dataclass(frozen=True)
class RepositoryStatus:
    node_id: str
    slug: str
    watermark: datetime | None
    issue_count: int
    title_recovery: dict[str, int]
    body_recovery: dict[str, int]
    details_incomplete: int
    upstream_status: dict[str, int]
    link_count: int
    current_links: int
    current_older_same_repo: int
    current_closed_duplicate_older: int
    missing_targets: int
    non_issue_targets: int
    latest_run: RunStatus | None


def collect_status(engine: Engine) -> list[RepositoryStatus]:
    with Session(engine) as session:
        repositories = list(
            session.scalars(select(Repository).order_by(Repository.owner, Repository.name)).all()
        )
        results: list[RepositoryStatus] = []
        for repository in repositories:
            repository_id = repository.id
            slug = f"{repository.owner}/{repository.name}"

            issue_count = int(
                session.scalar(
                    select(func.count(Issue.id)).where(Issue.repository_id == repository_id)
                )
                or 0
            )
            title_recovery = _counts(
                session,
                select(Issue.title_recovery, func.count(Issue.id))
                .where(Issue.repository_id == repository_id)
                .group_by(Issue.title_recovery),
            )
            body_recovery = _counts(
                session,
                select(Issue.body_recovery, func.count(Issue.id))
                .where(Issue.repository_id == repository_id)
                .group_by(Issue.body_recovery),
            )
            upstream_status = _counts(
                session,
                select(Issue.upstream_status, func.count(Issue.id))
                .where(Issue.repository_id == repository_id)
                .group_by(Issue.upstream_status),
            )
            details_incomplete = int(
                session.scalar(
                    select(func.count(Issue.id)).where(
                        Issue.repository_id == repository_id,
                        Issue.details_complete.is_(False),
                    )
                )
                or 0
            )

            link_filter = Issue.repository_id == repository_id
            link_count = _joined_link_count(session, link_filter)
            current_links = _joined_link_count(
                session, link_filter, DuplicateLink.is_current.is_(True)
            )
            same_repo_older = (
                (DuplicateLink.is_current.is_(True))
                & (DuplicateLink.canonical_repository == slug)
                & (DuplicateLink.canonical_created_at < Issue.created_at)
            )
            current_older_same_repo = _joined_link_count(session, link_filter, same_repo_older)
            current_closed_duplicate_older = _joined_link_count(
                session,
                link_filter,
                same_repo_older & (Issue.state == "CLOSED") & (Issue.state_reason == "DUPLICATE"),
            )
            missing_targets = _joined_link_count(
                session,
                link_filter,
                DuplicateLink.target_kind == "missing",
            )
            non_issue_targets = _joined_link_count(
                session,
                link_filter,
                DuplicateLink.target_kind == "not_issue",
            )

            latest_run_row = session.scalar(
                select(SyncRun)
                .where(SyncRun.repository_id == repository_id)
                .order_by(SyncRun.id.desc())
                .limit(1)
            )
            latest_run = (
                RunStatus(
                    id=latest_run_row.id,
                    mode=latest_run_row.mode,
                    status=latest_run_row.status,
                    started_at=latest_run_row.started_at,
                    finished_at=latest_run_row.finished_at,
                    inserted=latest_run_row.inserted_count,
                    updated=latest_run_row.updated_count,
                    unchanged=latest_run_row.unchanged_count,
                    upstream_total_start=latest_run_row.upstream_total_start,
                    upstream_total_end=latest_run_row.upstream_total_end,
                    retry_count=latest_run_row.retry_count,
                    api_points_used=latest_run_row.api_points_used,
                    error_count=len(latest_run_row.error_list or []),
                    errors=_error_pairs(latest_run_row.error_list),
                )
                if latest_run_row is not None
                else None
            )
            results.append(
                RepositoryStatus(
                    node_id=repository.node_id,
                    slug=slug,
                    watermark=repository.last_successful_watermark,
                    issue_count=issue_count,
                    title_recovery=title_recovery,
                    body_recovery=body_recovery,
                    details_incomplete=details_incomplete,
                    upstream_status=upstream_status,
                    link_count=link_count,
                    current_links=current_links,
                    current_older_same_repo=current_older_same_repo,
                    current_closed_duplicate_older=current_closed_duplicate_older,
                    missing_targets=missing_targets,
                    non_issue_targets=non_issue_targets,
                    latest_run=latest_run,
                )
            )
    return results


def format_status(statuses: list[RepositoryStatus]) -> str:
    if not statuses:
        return "No repositories have been ingested."
    lines: list[str] = []
    for status in statuses:
        lines.append(f"Repository {status.slug} ({status.node_id})")
        lines.append(f"  issues={status.issue_count}")
        lines.append(f"  watermark={_format_time(status.watermark)}")
        lines.append(
            "  title_recovery="
            + ",".join(f"{name}={count}" for name, count in sorted(status.title_recovery.items()))
        )
        lines.append(
            "  body_recovery="
            + ",".join(f"{name}={count}" for name, count in sorted(status.body_recovery.items()))
        )
        lines.append(f"  details_incomplete={status.details_incomplete}")
        lines.append(
            "  upstream_status="
            + ",".join(f"{name}={count}" for name, count in sorted(status.upstream_status.items()))
        )
        lines.append(f"  duplicate_links={status.link_count}")
        lines.append(f"  current_duplicate_links={status.current_links}")
        lines.append(
            f"  current_older_same_repo={status.current_older_same_repo} "
            f"current_closed_duplicate_older={status.current_closed_duplicate_older}"
        )
        lines.append(
            f"  missing_targets={status.missing_targets} "
            f"non_issue_targets={status.non_issue_targets}"
        )
        run = status.latest_run
        if run is not None:
            lines.append(
                f"  latest_run={run.id} mode={run.mode} status={run.status} "
                f"inserted={run.inserted} updated={run.updated} "
                f"unchanged={run.unchanged} "
                f"upstream_start={run.upstream_total_start} "
                f"upstream_end={run.upstream_total_end} "
                f"retries={run.retry_count} api_points={run.api_points_used} "
                f"errors={run.error_count} "
                f"started={_format_time(run.started_at)} "
                f"finished={_format_time(run.finished_at)}"
            )
            lines.append(f"  latest_run_errors={format_failure_list(run.errors)}")
        else:
            lines.append("  latest_run=none")
    return "\n".join(lines)


def _counts(session: Session, statement: Any) -> dict[str, int]:
    return {str(key): int(cast(int, count)) for key, count in session.execute(statement).all()}


def _error_pairs(value: object) -> tuple[tuple[int | None, str], ...]:
    if not isinstance(value, list):
        return ()
    pairs: list[tuple[int | None, str]] = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        number = entry.get("issue_number")
        error_type = entry.get("error_type")
        if (number is None or isinstance(number, int)) and isinstance(error_type, str):
            pairs.append((number, error_type))
    return tuple(pairs)


def format_failure_list(errors: Iterable[tuple[int | None, str]]) -> str:
    rendered = [
        f"{number if number is not None else 'global'}:{error_type}"
        for number, error_type in errors
    ]
    return ",".join(rendered) if rendered else "none"


def _joined_link_count(
    session: Session,
    issue_filter: Any,
    extra_filter: Any | None = None,
) -> int:
    statement = (
        select(func.count(DuplicateLink.id))
        .select_from(DuplicateLink)
        .join(Issue, Issue.id == DuplicateLink.duplicate_issue_id)
        .where(issue_filter)
    )
    if extra_filter is not None:
        statement = statement.where(extra_filter)
    return int(session.scalar(statement) or 0)


def _format_time(value: datetime | None) -> str:
    if value is None:
        return "none"
    return value.isoformat()
