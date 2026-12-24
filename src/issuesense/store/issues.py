"""Read-only issue repository backed by the IssueSense PostgreSQL tables.

The repository never writes. Every method opens a short-lived session so a
stale or restarted database connection is retried by SQLAlchemy's pool.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.contracts import (
    IssueDetail,
    IssueRef,
    IssueState,
    IssueSummary,
    RepositorySummary,
)
from issuesense.models import Issue, Repository

# A body is reported as truncated when the stored snapshot itself is marked as
# incomplete. The API never cuts a stored body: no such cut is recorded.
_INCOMPLETE_TEXT = frozenset({"incomplete", "unavailable"})


def issue_summary(issue: Issue, repository: str) -> IssueSummary:
    """Convert an ORM issue row to the public summary type."""

    return IssueSummary(
        ref=IssueRef(node_id=issue.node_id, repository=repository, number=issue.number),
        title=issue.title,
        state=IssueState(issue.state),
        state_reason=issue.state_reason,
        labels=tuple(issue.labels),
        created_at=issue.created_at,
        closed_at=issue.closed_at,
        url=issue.url,
    )


class SqlIssueRepository:
    """Implement :class:`issuesense.contracts.IssueRepository` on PostgreSQL."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def repositories(self) -> tuple[RepositorySummary, ...]:
        with Session(self._engine) as session:
            rows = session.execute(
                select(Repository, func.count(Issue.id))
                .outerjoin(Issue, Issue.repository_id == Repository.id)
                .group_by(Repository.id)
                .order_by(Repository.owner, Repository.name)
            ).all()
            return tuple(
                RepositorySummary(
                    slug=f"{repository.owner}/{repository.name}",
                    issue_count=int(issue_count),
                    last_synced_at=repository.last_successful_watermark,
                )
                for repository, issue_count in rows
            )

    def get_many(self, node_ids: Sequence[str]) -> dict[str, IssueSummary]:
        wanted = list(dict.fromkeys(node_ids))
        if not wanted:
            return {}
        with Session(self._engine) as session:
            rows = session.execute(
                select(Issue, Repository.owner, Repository.name)
                .join(Repository, Repository.id == Issue.repository_id)
                .where(Issue.node_id.in_(wanted))
            ).all()
            return {
                issue.node_id: issue_summary(issue, f"{owner}/{name}")
                for issue, owner, name in rows
            }

    def get(self, repository: str, number: int) -> IssueDetail | None:
        owner, separator, name = repository.partition("/")
        if not separator or not owner or not name:
            return None
        with Session(self._engine) as session:
            row = session.execute(
                select(Issue)
                .join(Repository, Repository.id == Issue.repository_id)
                .where(
                    Repository.owner == owner,
                    Repository.name == name,
                    Issue.number == number,
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            return IssueDetail(
                summary=issue_summary(row, repository),
                body=row.body,
                body_truncated=(not row.details_complete or row.body_recovery in _INCOMPLETE_TEXT),
            )
