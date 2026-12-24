"""Raw GitHub data used by the resolution-evidence fetch.

These types are deliberately small and transport-shaped.  Nothing in this
module stores an author name or an author ID: comment authors are compared in
memory and reduced to a kind and a boolean before they reach the database.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class PageInfo:
    has_next_page: bool
    end_cursor: str | None


@dataclass(frozen=True)
class Page[T]:
    nodes: tuple[T, ...]
    page_info: PageInfo
    total_count: int | None = None


@dataclass(frozen=True)
class RawPullRequest:
    node_id: str
    repository: str
    number: int
    title: str
    state: str
    url: str
    created_at: datetime
    closed_at: datetime | None
    merged_at: datetime | None


@dataclass(frozen=True)
class RawChangedFile:
    path: str
    change_type: str
    additions: int
    deletions: int


@dataclass(frozen=True)
class RawComment:
    node_id: str
    url: str
    body: str
    author_association: str
    author_kind: str
    is_issue_author: bool
    is_minimized: bool
    minimized_reason: str | None
    created_at: datetime
    last_edited_at: datetime | None


@dataclass(frozen=True)
class RawTimelineEvent:
    node_id: str
    kind: str
    created_at: datetime
    state_reason: str | None = None
    closing_pr: RawPullRequest | None = None
    closing_commit_id: str | None = None


@dataclass(frozen=True)
class RawCrossReference:
    node_id: str
    created_at: datetime
    pull_request: RawPullRequest | None


@dataclass(frozen=True)
class RawIssue:
    node_id: str
    number: int
    url: str
    state: str
    state_reason: str | None
    updated_at: datetime
    comments: Page[RawComment]
    closing: Page[RawPullRequest]
    closing_auto: Page[RawPullRequest]
    timeline: Page[RawTimelineEvent]
    cross_references: Page[RawCrossReference]
