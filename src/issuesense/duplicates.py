"""Build provenance-preserving duplicate-link evidence from issue data."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime

from issuesense.domain import LinkSource, MarkerRole, TargetKind
from issuesense.errors import GitHubSchemaError
from issuesense.github.models import (
    KNOWN_TIMELINE_TYPENAMES,
    DuplicateTarget,
    IssueData,
    TimelineEvent,
)


@dataclass(frozen=True)
class DuplicateLink:
    record_key: str
    canonical_node_id: str | None
    canonical_number: int | None
    canonical_repository: str | None
    canonical_created_at: datetime | None
    target_kind: TargetKind
    target_typename: str | None
    source: LinkSource
    evidence_event_id: str | None
    marked_at: datetime | None
    removed_at: datetime | None
    removed_event_id: str | None
    is_current: bool
    marker_role: MarkerRole


def classify_marker_role(
    *,
    actor_login: str | None,
    actor_typename: str | None,
    issue_author_login: str | None,
) -> MarkerRole:
    """Compare logins in memory and return only the non-identifying role."""

    if actor_login is None:
        return MarkerRole.UNKNOWN
    if actor_typename == "Bot" or actor_login.endswith("[bot]"):
        return MarkerRole.BOT
    if issue_author_login is None:
        return MarkerRole.UNKNOWN
    if actor_login == issue_author_login:
        return MarkerRole.ISSUE_AUTHOR
    return MarkerRole.OTHER_USER


def build_duplicate_links(issue: IssueData) -> tuple[DuplicateLink, ...]:
    """Return one current-field row plus timeline evidence rows.

    ``Issue.duplicateOf`` is the sole source of current-state truth.  Timeline
    evidence carries historical targets and marked/removed timestamps.  A
    matching unmarked event is attached to the latest unmatched mark or close
    row for the same target; an orphan unmarked event becomes its own row.
    """

    for event in issue.timeline:
        if event.typename not in KNOWN_TIMELINE_TYPENAMES:
            raise GitHubSchemaError("GitHub schema mismatch: unsupported timeline event typename")

    current = issue.duplicate_of
    links: list[DuplicateLink] = []
    if current is not None:
        fields = _target_fields(current)
        latest_marker = _latest_matching_marker(issue, current)
        marker_role = (
            classify_marker_role(
                actor_login=latest_marker.actor_login,
                actor_typename=latest_marker.actor_typename,
                issue_author_login=issue.author_login,
            )
            if latest_marker is not None
            else MarkerRole.UNKNOWN
        )
        links.append(
            DuplicateLink(
                record_key="issue_duplicate_of",
                canonical_node_id=fields.node_id,
                canonical_number=fields.number,
                canonical_repository=fields.repository,
                canonical_created_at=fields.created_at,
                target_kind=fields.kind,
                target_typename=fields.typename,
                source=LinkSource.ISSUE_DUPLICATE_OF,
                evidence_event_id=None,
                marked_at=latest_marker.created_at if latest_marker is not None else None,
                removed_at=None,
                removed_event_id=None,
                is_current=True,
                marker_role=marker_role,
            )
        )

    ordered = sorted(
        enumerate(issue.timeline),
        key=lambda item: (
            item[1].created_at is None,
            item[1].created_at or issue.created_at,
            item[0],
        ),
    )
    for index, event in ordered:
        if event.typename == "MarkedAsDuplicateEvent":
            links.append(
                _event_link(
                    issue,
                    event,
                    index=index,
                    source=LinkSource.MARKED_AS_DUPLICATE_EVENT,
                    marked_at=event.created_at,
                    is_current=False,
                )
            )
        elif event.typename == "ClosedEvent" and (
            event.canonical is not None or event.state_reason == "DUPLICATE"
        ):
            links.append(
                _event_link(
                    issue,
                    event,
                    index=index,
                    source=LinkSource.CLOSED_EVENT_DUPLICATE_OF,
                    marked_at=event.created_at,
                    is_current=False,
                )
            )

    for index, event in ordered:
        if event.typename != "UnmarkedAsDuplicateEvent":
            continue
        match_index = _find_mark_to_remove(links, event)
        if match_index is not None:
            matched = links[match_index]
            links[match_index] = replace(
                matched,
                removed_at=event.created_at,
                removed_event_id=event.node_id,
            )
            continue
        links.append(
            _event_link(
                issue,
                event,
                index=index,
                source=LinkSource.UNMARKED_AS_DUPLICATE_EVENT,
                marked_at=None,
                is_current=False,
                removed_at=event.created_at,
            )
        )

    if sum(1 for link in links if link.is_current) > 1:
        raise AssertionError("at most one duplicate link may be current")
    return tuple(links)


def _latest_matching_marker(
    issue: IssueData,
    current: DuplicateTarget,
) -> TimelineEvent | None:
    matches: list[tuple[datetime, int, TimelineEvent]] = []
    for index, event in enumerate(issue.timeline):
        if event.created_at is None:
            continue
        if event.typename == "MarkedAsDuplicateEvent":
            eligible = True
        elif event.typename == "ClosedEvent":
            eligible = event.canonical is not None or event.state_reason == "DUPLICATE"
        else:
            continue
        if eligible and _same_target(event.canonical, current):
            matches.append((event.created_at, index, event))
    if not matches:
        return None
    return max(matches, key=lambda item: (item[0], item[1]))[2]


@dataclass(frozen=True)
class _TargetFields:
    kind: TargetKind
    typename: str | None
    node_id: str | None
    number: int | None
    repository: str | None
    created_at: datetime | None


def _target_fields(target: DuplicateTarget | None) -> _TargetFields:
    if target is None:
        return _TargetFields(
            kind=TargetKind.MISSING,
            typename=None,
            node_id=None,
            number=None,
            repository=None,
            created_at=None,
        )
    if target.typename != "Issue":
        return _TargetFields(
            kind=TargetKind.NOT_ISSUE if target.typename is not None else TargetKind.MISSING,
            typename=target.typename,
            node_id=None,
            number=None,
            repository=None,
            created_at=None,
        )
    return _TargetFields(
        kind=TargetKind.ISSUE,
        typename=target.typename,
        node_id=target.node_id,
        number=target.number,
        repository=target.repository,
        created_at=target.created_at,
    )


def _event_link(
    issue: IssueData,
    event: TimelineEvent,
    *,
    index: int,
    source: LinkSource,
    marked_at: datetime | None,
    is_current: bool,
    removed_at: datetime | None = None,
) -> DuplicateLink:
    fields = _target_fields(event.canonical)
    identifier = event.node_id if event.node_id is not None else f"index-{index}"
    return DuplicateLink(
        record_key=f"{source}:{identifier}",
        canonical_node_id=fields.node_id,
        canonical_number=fields.number,
        canonical_repository=fields.repository,
        canonical_created_at=fields.created_at,
        target_kind=fields.kind,
        target_typename=fields.typename,
        source=source,
        evidence_event_id=event.node_id,
        marked_at=marked_at,
        removed_at=removed_at,
        removed_event_id=event.node_id if removed_at is not None else None,
        is_current=is_current,
        marker_role=classify_marker_role(
            actor_login=event.actor_login,
            actor_typename=event.actor_typename,
            issue_author_login=issue.author_login,
        ),
    )


def _same_target(left: DuplicateTarget | None, right: DuplicateTarget | None) -> bool:
    if left is None or right is None:
        return False
    if left.typename != right.typename:
        return False
    if left.node_id is not None and right.node_id is not None:
        return left.node_id == right.node_id
    return (
        left.number is not None
        and left.number == right.number
        and left.repository is not None
        and left.repository == right.repository
    )


def _find_mark_to_remove(
    links: list[DuplicateLink],
    unmarked: TimelineEvent,
) -> int | None:
    for index in range(len(links) - 1, -1, -1):
        link = links[index]
        if link.source in {
            LinkSource.ISSUE_DUPLICATE_OF,
            LinkSource.UNMARKED_AS_DUPLICATE_EVENT,
        }:
            continue
        if link.removed_at is not None or link.marked_at is None:
            continue
        if unmarked.created_at is not None and link.marked_at > unmarked.created_at:
            continue
        if _target_matches_link(unmarked.canonical, link):
            return index
    return None


def _target_matches_link(target: DuplicateTarget | None, link: DuplicateLink) -> bool:
    if target is None:
        return link.target_kind == TargetKind.MISSING
    if target.typename != link.target_typename:
        return False
    if target.node_id is not None and link.canonical_node_id is not None:
        return target.node_id == link.canonical_node_id
    if target.number is not None and link.canonical_number is not None:
        return target.number == link.canonical_number
    return link.target_kind == TargetKind.NOT_ISSUE
