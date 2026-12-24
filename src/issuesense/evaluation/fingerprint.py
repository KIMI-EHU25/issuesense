"""Content fingerprints for a frozen repository snapshot.

Text values are hashed before serialization; the fingerprint never contains or
prints issue text.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.models import DuplicateLink, Issue, IssueTextVersion, Repository

FINGERPRINT_VERSION = "issue-values-v1"


@dataclass(frozen=True)
class RepositoryFingerprint:
    slug: str
    fingerprint: str
    issue_count: int
    version_count: int
    link_count: int


def fingerprint_repository(engine: Engine, slug: str) -> RepositoryFingerprint:
    with Session(engine) as session:
        repository = _repository(session, slug)
        return _fingerprint(session, repository)


def fingerprint_all(engine: Engine) -> dict[str, RepositoryFingerprint]:
    with Session(engine) as session:
        repositories = session.scalars(
            select(Repository).order_by(Repository.owner, Repository.name)
        ).all()
        return {f"{repo.owner}/{repo.name}": _fingerprint(session, repo) for repo in repositories}


def _repository(session: Session, slug: str) -> Repository:
    owner, separator, name = slug.partition("/")
    if separator != "/" or not owner or not name:
        raise ValueError("repository slug must be owner/name")
    repository = session.scalar(
        select(Repository).where(Repository.owner == owner, Repository.name == name)
    )
    if repository is None:
        raise ValueError(f"repository not stored: {slug}")
    return repository


def _fingerprint(session: Session, repository: Repository) -> RepositoryFingerprint:
    slug = f"{repository.owner}/{repository.name}"
    digest = hashlib.sha256()
    digest.update(b"issuesense-repository-fingerprint-v1\0" + slug.encode("utf-8") + b"\n")
    issues = session.scalars(
        select(Issue).where(Issue.repository_id == repository.id).order_by(Issue.number)
    ).all()
    for issue in issues:
        _update(
            digest,
            [
                "issue",
                issue.node_id,
                issue.number,
                _text_digest(issue.title),
                _text_digest(issue.body),
                issue.state,
                issue.state_reason,
                list(issue.labels),
                _iso(issue.created_at),
                _iso(issue.updated_at),
                _iso(issue.closed_at),
                _iso(issue.last_edited_at),
                issue.url,
                issue.title_recovery,
                issue.body_recovery,
                issue.content_digest,
                issue.upstream_status,
                issue.details_complete,
                _iso(issue.last_seen_at),
            ],
        )

    versions = session.execute(
        select(IssueTextVersion, Issue.number)
        .join(Issue, Issue.id == IssueTextVersion.issue_id)
        .where(Issue.repository_id == repository.id)
        .order_by(
            Issue.number,
            IssueTextVersion.field,
            IssueTextVersion.sequence,
            IssueTextVersion.version_key,
        )
    ).all()
    for version, issue_number in versions:
        _update(
            digest,
            [
                "version",
                issue_number,
                version.field,
                _iso(version.valid_from),
                _text_digest(version.text),
                version.source,
                version.upstream_event_id,
                version.is_gap,
                version.version_key,
                version.sequence,
            ],
        )

    links = session.execute(
        select(DuplicateLink, Issue.number)
        .join(Issue, Issue.id == DuplicateLink.duplicate_issue_id)
        .where(Issue.repository_id == repository.id)
        .order_by(Issue.number, DuplicateLink.record_key)
    ).all()
    for link, issue_number in links:
        _update(
            digest,
            [
                "link",
                issue_number,
                link.record_key,
                link.canonical_node_id,
                link.canonical_number,
                link.canonical_repository,
                _iso(link.canonical_created_at),
                link.target_kind,
                link.target_typename,
                link.source,
                link.evidence_event_id,
                _iso(link.marked_at),
                _iso(link.removed_at),
                link.removed_event_id,
                link.is_current,
                link.marker_role,
            ],
        )
    return RepositoryFingerprint(
        slug=slug,
        fingerprint=digest.hexdigest(),
        issue_count=len(issues),
        version_count=len(versions),
        link_count=len(links),
    )


def _update(digest: hashlib._Hash, row: list[object]) -> None:
    serialized = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    digest.update(serialized.encode("utf-8") + b"\n")


def _text_digest(value: str | None) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()
