"""Helpers shared by the resolution-evidence tests."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.models import (
    ChangedFile,
    DuplicateLink,
    Issue,
    IssueComment,
    IssueEvidenceState,
    IssuePullRequestLink,
    PullRequest,
    Repository,
)
from tests.factories import T0, T1, T2, T4


def reset_evidence_tables(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE TABLE duplicate_link, issue_text_version, issue, sync_run, "
                "repository, pull_request, changed_file, issue_pr_link, issue_comment, "
                "issue_evidence_state RESTART IDENTITY CASCADE"
            )
        )


@pytest.fixture
def evidence_db(clean_db: Engine) -> Iterator[Engine]:
    reset_evidence_tables(clean_db)
    yield clean_db


def node_for(number: int) -> str:
    return f"I_issue_{number}"


def seed_repository(
    engine: Engine, slug: str = "astral-sh/uv", *, node_id: str | None = None
) -> int:
    owner, name = slug.split("/", 1)
    with Session(engine) as session, session.begin():
        existing = session.query(Repository).filter_by(owner=owner, name=name).one_or_none()
        if existing is not None:
            return existing.id
        repository = Repository(
            node_id=node_id or f"R_{owner}_{name}",
            owner=owner,
            name=name,
        )
        session.add(repository)
        session.flush()
        return repository.id


def seed_issue(
    engine: Engine,
    *,
    repository_id: int,
    number: int,
    node_id: str | None = None,
    state: str = "OPEN",
    state_reason: str | None = None,
    updated_at: datetime = T4,
    url: str | None = None,
    closed_at: datetime | None = None,
) -> int:
    with Session(engine) as session, session.begin():
        issue = Issue(
            repository_id=repository_id,
            node_id=node_id or node_for(number),
            number=number,
            title="Example issue",
            body="Example body",
            state=state,
            state_reason=state_reason,
            labels=[],
            created_at=T0,
            updated_at=updated_at,
            closed_at=closed_at,
            last_edited_at=None,
            url=url or f"https://github.com/astral-sh/uv/issues/{number}",
            title_recovery="unchanged",
            body_recovery="unchanged",
            content_digest="0" * 64,
            upstream_status="present",
            details_complete=True,
            last_seen_at=T4,
        )
        session.add(issue)
        session.flush()
        return issue.id


def seed_state(
    engine: Engine,
    issue_id: int,
    *,
    status: str = "complete",
    issue_updated_at: datetime = T4,
    fetched_at: datetime = T4,
    comments_total: int | None = 0,
    comments_stored: int = 0,
    links_complete: bool = True,
    last_closed_at: datetime | None = None,
    last_reopened_at: datetime | None = None,
    error_type: str | None = None,
) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            IssueEvidenceState(
                issue_id=issue_id,
                status=status,
                issue_updated_at=issue_updated_at,
                fetched_at=fetched_at,
                comments_total=comments_total,
                comments_stored=comments_stored,
                links_complete=links_complete,
                last_closed_at=last_closed_at,
                last_reopened_at=last_reopened_at,
                error_type=error_type,
            )
        )


def seed_pull_request(
    engine: Engine,
    node_id: str,
    *,
    repository: str = "astral-sh/uv",
    number: int = 10,
    state: str = "MERGED",
    merged_at: datetime | None = None,
    closed_at: datetime | None = None,
    created_at: datetime = T0,
    title: str = "Example pull request",
    url: str | None = None,
    changed_file_count: int | None = None,
    files_complete: bool = False,
    last_seen_at: datetime = T4,
) -> int:
    if merged_at is None and state == "MERGED":
        merged_at = T2
    if closed_at is None and state != "OPEN":
        closed_at = merged_at or T2
    with Session(engine) as session, session.begin():
        row = PullRequest(
            node_id=node_id,
            repository_full_name=repository,
            number=number,
            title=title,
            state=state,
            url=url or f"https://github.com/{repository}/pull/{number}",
            created_at=created_at,
            closed_at=closed_at,
            merged_at=merged_at,
            changed_file_count=changed_file_count,
            files_complete=files_complete,
            last_seen_at=last_seen_at,
        )
        session.add(row)
        session.flush()
        return row.id


def seed_link(
    engine: Engine,
    issue_id: int,
    pull_request_id: int,
    *,
    relation: str = "closing",
    source: str = "closing_reference",
    source_key: str = "all",
    manually_linked: bool | None = None,
    linked_at: datetime | None = T2,
    source_url: str | None = None,
) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            IssuePullRequestLink(
                issue_id=issue_id,
                pull_request_id=pull_request_id,
                relation=relation,
                source=source,
                source_key=source_key,
                source_url=source_url,
                manually_linked=manually_linked,
                linked_at=linked_at,
                last_seen_at=T4,
            )
        )


def seed_comment(
    engine: Engine,
    issue_id: int,
    *,
    node_id: str = "C_1",
    body: str,
    url: str | None = None,
    author_association: str = "MEMBER",
    author_kind: str = "user",
    is_issue_author: bool = False,
    is_minimized: bool = False,
    minimized_reason: str | None = None,
    created_at: datetime = T1,
    last_edited_at: datetime | None = None,
) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            IssueComment(
                issue_id=issue_id,
                node_id=node_id,
                url=url or f"https://github.com/astral-sh/uv/issues/1#issuecomment-{node_id}",
                body=body,
                author_association=author_association,
                author_kind=author_kind,
                is_issue_author=is_issue_author,
                is_minimized=is_minimized,
                minimized_reason=minimized_reason,
                created_at=created_at,
                last_edited_at=last_edited_at,
                last_seen_at=T4,
            )
        )


def seed_changed_file(
    engine: Engine,
    pull_request_id: int,
    *,
    path: str = "src/example.py",
    change_type: str = "MODIFIED",
    additions: int = 1,
    deletions: int = 0,
) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            ChangedFile(
                pull_request_id=pull_request_id,
                path=path,
                change_type=change_type,
                additions=additions,
                deletions=deletions,
            )
        )


def seed_duplicate(
    engine: Engine,
    issue_id: int,
    *,
    record_key: str = "dup-1",
    target_repository: str = "astral-sh/uv",
    target_number: int = 999,
) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            DuplicateLink(
                duplicate_issue_id=issue_id,
                record_key=record_key,
                canonical_node_id="I_duplicate_target",
                canonical_number=target_number,
                canonical_repository=target_repository,
                canonical_created_at=T0,
                target_kind="issue",
                target_typename="Issue",
                source="issue_duplicate_of",
                evidence_event_id=None,
                marked_at=T0,
                removed_at=None,
                removed_event_id=None,
                is_current=True,
                marker_role="other_user",
            )
        )
