"""Content-level spot verification of stored issues against GitHub."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import or_, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.duplicates import DuplicateLink as DuplicateLinkData
from issuesense.duplicates import build_duplicate_links
from issuesense.errors import (
    GraphQLResponseError,
    IssueSenseError,
    RetryLimitError,
)
from issuesense.github.models import IssueData
from issuesense.history import TextVersion, build_text_history, issue_content_digest
from issuesense.models import (
    DuplicateLink,
    Issue,
    IssueTextVersion,
    Repository,
)

TARGETED_CATEGORIES = (
    "edited",
    "renamed",
    "unmarked_duplicate",
    "newer_target",
    "incomplete_history",
)
TARGETED_SAMPLE_SIZE = 2
RANDOM_SAMPLE_SIZE = 20
RANDOM_SEED = 7


class VerificationSource(Protocol):
    def fetch_issue_by_node(self, node_id: str) -> IssueData | None: ...


@dataclass(frozen=True)
class VerifyMismatch:
    issue_number: int | None
    area: str


@dataclass(frozen=True)
class VerificationResult:
    repository_slug: str
    random_numbers: tuple[int, ...]
    targeted: dict[str, tuple[int, ...]]
    checked: int
    mismatches: tuple[VerifyMismatch, ...]


def verify_repository(
    engine: Engine,
    source: VerificationSource,
    repository_slug: str,
) -> VerificationResult:
    owner, name = repository_slug.split("/", 1)
    with Session(engine) as session:
        repository = session.scalar(
            select(Repository).where(
                Repository.owner == owner,
                Repository.name == name,
            )
        )
        if repository is None:
            raise IssueSenseError("Repository has not been ingested")
        repository_id = repository.id
        all_numbers = sorted(
            session.scalars(select(Issue.number).where(Issue.repository_id == repository_id)).all()
        )
        targeted = _targeted_samples(session, repository_id)

    random_numbers = tuple(
        sorted(
            random.Random(RANDOM_SEED).sample(
                all_numbers,
                min(RANDOM_SAMPLE_SIZE, len(all_numbers)),
            )
        )
    )
    all_selected = set(random_numbers)
    for numbers in targeted.values():
        all_selected.update(numbers)

    mismatches: list[VerifyMismatch] = []
    with Session(engine) as session:
        rows = list(
            session.scalars(
                select(Issue).where(
                    Issue.repository_id == repository_id,
                    Issue.number.in_(all_selected),
                )
            ).all()
        )
        by_number = {row.number: row for row in rows}
        issue_ids = [row.id for row in rows]
        versions_by_issue: dict[int, list[IssueTextVersion]] = defaultdict(list)
        links_by_issue: dict[int, list[DuplicateLink]] = defaultdict(list)
        if issue_ids:
            for version in session.scalars(
                select(IssueTextVersion).where(IssueTextVersion.issue_id.in_(issue_ids))
            ).all():
                versions_by_issue[version.issue_id].append(version)
            for link in session.scalars(
                select(DuplicateLink).where(DuplicateLink.duplicate_issue_id.in_(issue_ids))
            ).all():
                links_by_issue[link.duplicate_issue_id].append(link)

        for number in sorted(all_selected):
            row = by_number.get(number)
            if row is None:
                mismatches.append(VerifyMismatch(issue_number=number, area="issue_missing_locally"))
                continue
            try:
                fresh = source.fetch_issue_by_node(row.node_id)
            except Exception as exc:
                mismatches.append(
                    VerifyMismatch(
                        issue_number=number,
                        area=f"fetch_failed:{_safe_error_category(exc)}",
                    )
                )
                continue
            if fresh is None:
                mismatches.append(VerifyMismatch(issue_number=number, area="fetch_missing"))
                continue
            mismatches.extend(
                VerifyMismatch(issue_number=number, area=area)
                for area in _compare_issue(
                    row,
                    fresh,
                    versions_by_issue.get(row.id, []),
                    links_by_issue.get(row.id, []),
                )
            )

    return VerificationResult(
        repository_slug=repository_slug,
        random_numbers=random_numbers,
        targeted=targeted,
        checked=len(all_selected),
        mismatches=tuple(mismatches),
    )


def _targeted_samples(
    session: Session,
    repository_id: int,
) -> dict[str, tuple[int, ...]]:
    edited = (
        select(Issue.number)
        .join(IssueTextVersion, IssueTextVersion.issue_id == Issue.id)
        .where(
            Issue.repository_id == repository_id,
            IssueTextVersion.source == "edit",
        )
    )
    renamed = (
        select(Issue.number)
        .join(IssueTextVersion, IssueTextVersion.issue_id == Issue.id)
        .where(
            Issue.repository_id == repository_id,
            IssueTextVersion.source == "rename",
        )
    )
    unmarked = (
        select(Issue.number)
        .join(DuplicateLink, DuplicateLink.duplicate_issue_id == Issue.id)
        .where(
            Issue.repository_id == repository_id,
            or_(
                DuplicateLink.removed_at.is_not(None),
                DuplicateLink.source == "unmarked_as_duplicate_event",
            ),
        )
    )
    newer = (
        select(Issue.number)
        .join(DuplicateLink, DuplicateLink.duplicate_issue_id == Issue.id)
        .where(
            Issue.repository_id == repository_id,
            DuplicateLink.is_current.is_(True),
            DuplicateLink.canonical_created_at > Issue.created_at,
        )
    )
    incomplete = select(Issue.number).where(
        Issue.repository_id == repository_id,
        or_(
            Issue.title_recovery == "incomplete",
            Issue.body_recovery == "incomplete",
        ),
    )
    queries = {
        "edited": edited,
        "renamed": renamed,
        "unmarked_duplicate": unmarked,
        "newer_target": newer,
        "incomplete_history": incomplete,
    }
    return {
        category: tuple(
            sorted(
                int(number)
                for number in session.scalars(
                    query.distinct().order_by(Issue.number).limit(TARGETED_SAMPLE_SIZE)
                ).all()
            )
        )
        for category, query in queries.items()
    }


def _compare_issue(
    row: Issue,
    fresh: IssueData,
    db_versions: list[IssueTextVersion],
    db_links: list[DuplicateLink],
) -> list[str]:
    areas: list[str] = []
    history = build_text_history(fresh)
    details_complete = fresh.labels_complete and fresh.edits_complete and fresh.timeline_complete
    desired_current = {
        "title": fresh.title,
        "body": fresh.body,
        "state": fresh.state,
        "state_reason": fresh.state_reason,
        "labels": list(fresh.labels),
        "created_at": fresh.created_at,
        "updated_at": fresh.updated_at,
        "closed_at": fresh.closed_at,
        "last_edited_at": fresh.last_edited_at,
        "url": fresh.url,
        "content_digest": issue_content_digest(fresh),
        "title_recovery": history.title_recovery.value,
        "body_recovery": history.body_recovery.value,
        "details_complete": details_complete,
    }
    if any(getattr(row, name) != value for name, value in desired_current.items()):
        areas.append("issue_fields")

    desired_versions = {_desired_version_tuple(v) for v in history.versions}
    actual_versions = {_db_version_tuple(v) for v in db_versions}
    if desired_versions != actual_versions:
        areas.append("text_versions")

    desired_links = {_desired_link_tuple(link) for link in build_duplicate_links(fresh)}
    actual_links = {_db_link_tuple(link) for link in db_links}
    if desired_links != actual_links:
        areas.append("duplicate_links")

    if fresh.fetch_problems:
        areas.append("fetch_incomplete")
    return areas


def _desired_version_tuple(version: TextVersion) -> tuple[object, ...]:
    return (
        version.field.value,
        version.valid_from,
        version.text,
        version.source.value,
        version.upstream_event_id,
        version.is_gap,
        version.version_key,
        version.sequence,
    )


def _db_version_tuple(version: IssueTextVersion) -> tuple[object, ...]:
    return (
        version.field,
        version.valid_from,
        version.text,
        version.source,
        version.upstream_event_id,
        version.is_gap,
        version.version_key,
        version.sequence,
    )


def _desired_link_tuple(link: DuplicateLinkData) -> tuple[object, ...]:
    return (
        link.record_key,
        link.canonical_node_id,
        link.canonical_number,
        link.canonical_repository,
        link.canonical_created_at,
        link.target_kind.value,
        link.target_typename,
        link.source.value,
        link.evidence_event_id,
        link.marked_at,
        link.removed_at,
        link.removed_event_id,
        link.is_current,
        link.marker_role.value,
    )


def _db_link_tuple(link: DuplicateLink) -> tuple[object, ...]:
    return (
        link.record_key,
        link.canonical_node_id,
        link.canonical_number,
        link.canonical_repository,
        link.canonical_created_at,
        link.target_kind,
        link.target_typename,
        link.source,
        link.evidence_event_id,
        link.marked_at,
        link.removed_at,
        link.removed_event_id,
        link.is_current,
        link.marker_role,
    )


def _safe_error_category(exc: Exception) -> str:
    if isinstance(exc, GraphQLResponseError):
        return "graphql"
    if isinstance(exc, RetryLimitError):
        return "retry_exhausted"
    return type(exc).__name__.lower()
