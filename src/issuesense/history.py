"""Reconstructable title and body history and recovery classification."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from issuesense.domain import RecoveryStatus, TextField, TextSource
from issuesense.errors import GitHubSchemaError
from issuesense.github.models import (
    KNOWN_TIMELINE_TYPENAMES,
    IssueData,
    IssueEdit,
    TimelineEvent,
)
from issuesense.timeutil import canonical_timestamp


@dataclass(frozen=True)
class TextVersion:
    field: TextField
    valid_from: datetime
    text: str | None
    source: TextSource
    upstream_event_id: str | None
    is_gap: bool
    version_key: str
    sequence: int = 0

    def __post_init__(self) -> None:
        if self.is_gap and self.text is not None:
            raise ValueError("a gap cannot store text")
        if not self.is_gap and self.text is None:
            raise ValueError("a non-gap version must store text")


@dataclass(frozen=True)
class HistoryResult:
    title_recovery: RecoveryStatus
    body_recovery: RecoveryStatus
    versions: tuple[TextVersion, ...]


def normalize_crlf(value: str | None) -> str | None:
    """Normalize CRLF for the content digest without altering stored source text."""

    if value is None:
        return None
    return value.replace("\r\n", "\n")


def compute_content_digest(
    *,
    number: int,
    title: str,
    body: str | None,
    state: str,
    state_reason: str | None,
    labels: Sequence[str],
    created_at: datetime,
    closed_at: datetime | None,
) -> str:
    """Return the canonical content digest documented in the README.

    ``updatedAt`` is deliberately excluded because comment activity changes it
    without changing the issue's own searchable text or metadata.
    """

    payload = {
        "number": number,
        "title": title,
        "body": normalize_crlf(body),
        "state": state,
        "state_reason": state_reason,
        "labels": sorted(labels),
        "created_at": canonical_timestamp(created_at),
        "closed_at": canonical_timestamp(closed_at),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def issue_content_digest(issue: IssueData) -> str:
    return compute_content_digest(
        number=issue.number,
        title=issue.title,
        body=issue.body,
        state=issue.state,
        state_reason=issue.state_reason,
        labels=issue.labels,
        created_at=issue.created_at,
        closed_at=issue.closed_at,
    )


def build_text_history(issue: IssueData) -> HistoryResult:
    for event in issue.timeline:
        if event.typename not in KNOWN_TIMELINE_TYPENAMES:
            raise GitHubSchemaError("GitHub schema mismatch: unsupported timeline event typename")
    title_recovery, title_versions = _title_history(issue)
    body_recovery, body_versions = _body_history(issue)
    sequenced_title = tuple(
        replace(version, sequence=index) for index, version in enumerate(title_versions)
    )
    sequenced_body = tuple(
        replace(version, sequence=index) for index, version in enumerate(body_versions)
    )
    return HistoryResult(
        title_recovery=title_recovery,
        body_recovery=body_recovery,
        versions=sequenced_title + sequenced_body,
    )


def text_valid_at(
    versions: Iterable[TextVersion],
    field: TextField,
    moment: datetime,
) -> tuple[bool, str | None]:
    """Return ``(is_gap, text)`` using the latest version valid at ``moment``."""

    applicable = [
        version for version in versions if version.field == field and version.valid_from <= moment
    ]
    if not applicable:
        return True, None
    latest = max(applicable, key=lambda version: (version.valid_from, version.sequence))
    if latest.is_gap:
        return True, None
    return False, latest.text


def _title_history(issue: IssueData) -> tuple[RecoveryStatus, tuple[TextVersion, ...]]:
    renames = sorted(
        (
            (index, event)
            for index, event in enumerate(issue.timeline)
            if event.typename == "RenamedTitleEvent"
        ),
        key=lambda item: (
            item[1].created_at is None,
            item[1].created_at or issue.created_at,
            item[0],
        ),
    )
    if not renames:
        if issue.timeline_complete and _timeline_count_matches(issue):
            return RecoveryStatus.UNCHANGED, (
                TextVersion(
                    field=TextField.TITLE,
                    valid_from=issue.created_at,
                    text=issue.title,
                    source=TextSource.CURRENT,
                    upstream_event_id=None,
                    is_gap=False,
                    version_key="current",
                ),
            )
        return RecoveryStatus.UNAVAILABLE, (
            TextVersion(
                field=TextField.TITLE,
                valid_from=issue.created_at,
                text=None,
                source=TextSource.CURRENT,
                upstream_event_id=None,
                is_gap=True,
                version_key="missing-original",
            ),
        )

    versions: list[TextVersion] = []
    events = [event for _, event in renames]
    first = events[0]
    first_index = renames[0][0]
    creation_found = first.previous_title is not None
    if creation_found:
        versions.append(
            TextVersion(
                field=TextField.TITLE,
                valid_from=issue.created_at,
                text=first.previous_title,
                source=TextSource.RENAME,
                upstream_event_id=first.node_id,
                is_gap=False,
                version_key=_rename_initial_key(first, first_index),
            )
        )
    else:
        versions.append(
            TextVersion(
                field=TextField.TITLE,
                valid_from=issue.created_at,
                text=None,
                source=TextSource.RENAME,
                upstream_event_id=first.node_id,
                is_gap=True,
                version_key="missing-original",
            )
        )

    missing_event_field = False
    for index, event in renames:
        if event.created_at is None or event.current_title is None:
            missing_event_field = True
            continue
        versions.append(
            TextVersion(
                field=TextField.TITLE,
                valid_from=event.created_at,
                text=event.current_title,
                source=TextSource.RENAME,
                upstream_event_id=event.node_id,
                is_gap=False,
                version_key=_rename_key(event, index),
            )
        )

    chain_ok = _title_chain_ok(events)
    last_matches = events[-1].current_title == issue.title
    no_gaps = all(not version.is_gap for version in versions)
    if not creation_found:
        return RecoveryStatus.UNAVAILABLE, tuple(versions)
    if (
        issue.timeline_complete
        and _timeline_count_matches(issue)
        and not missing_event_field
        and chain_ok
        and last_matches
        and no_gaps
    ):
        return RecoveryStatus.RECOVERED, tuple(versions)
    return RecoveryStatus.INCOMPLETE, tuple(versions)


def _title_chain_ok(events: Sequence[TimelineEvent]) -> bool:
    for previous, current in itertools.pairwise(events):
        if (
            previous.current_title is None
            or current.previous_title is None
            or previous.current_title != current.previous_title
        ):
            return False
    return True


def _rename_initial_key(event: TimelineEvent, index: int) -> str:
    identifier = event.node_id if event.node_id is not None else f"index-{index}"
    return f"initial:{identifier}"


def _rename_key(event: TimelineEvent, index: int) -> str:
    identifier = event.node_id if event.node_id is not None else f"index-{index}"
    return f"rename:{identifier}"


def _body_history(issue: IssueData) -> tuple[RecoveryStatus, tuple[TextVersion, ...]]:
    edits = _sorted_edits(issue.edits)
    if not edits:
        if issue.edits_complete and _edits_count_matches(issue) and issue.last_edited_at is None:
            return RecoveryStatus.UNCHANGED, (
                TextVersion(
                    field=TextField.BODY,
                    valid_from=issue.created_at,
                    text=_body_text(issue.body),
                    source=TextSource.CURRENT,
                    upstream_event_id=None,
                    is_gap=False,
                    version_key="current",
                ),
            )
        return RecoveryStatus.UNAVAILABLE, (
            TextVersion(
                field=TextField.BODY,
                valid_from=issue.created_at,
                text=None,
                source=TextSource.CURRENT,
                upstream_event_id=None,
                is_gap=True,
                version_key="missing-original",
            ),
        )

    versions: list[TextVersion] = []
    first = edits[0]
    creation_found = (
        first.edited_at == issue.created_at and first.deleted_at is None and first.diff is not None
    )
    if not creation_found and first.edited_at > issue.created_at:
        versions.append(
            TextVersion(
                field=TextField.BODY,
                valid_from=issue.created_at,
                text=None,
                source=TextSource.CURRENT,
                upstream_event_id=None,
                is_gap=True,
                version_key="missing-original",
            )
        )

    for edit in edits:
        is_gap = edit.deleted_at is not None or edit.diff is None
        versions.append(
            TextVersion(
                field=TextField.BODY,
                valid_from=edit.edited_at,
                text=None if is_gap else edit.diff,
                source=TextSource.EDIT,
                upstream_event_id=edit.node_id,
                is_gap=is_gap,
                version_key=f"edit:{edit.node_id}",
            )
        )

    all_present = (
        issue.edits_complete
        and _edits_count_matches(issue)
        and not _edit_cap_reached(issue)
        and all(not version.is_gap for version in versions)
    )
    last = versions[-1]
    last_matches = not last.is_gap and last.text == _body_text(issue.body)
    if not creation_found:
        return RecoveryStatus.UNAVAILABLE, tuple(versions)
    if all_present and last_matches:
        return RecoveryStatus.RECOVERED, tuple(versions)
    return RecoveryStatus.INCOMPLETE, tuple(versions)


def _sorted_edits(edits: Sequence[IssueEdit]) -> list[IssueEdit]:
    by_id: dict[str, tuple[int, IssueEdit]] = {}
    for index, edit in enumerate(edits):
        by_id.setdefault(edit.node_id, (index, edit))
    # userContentEdits is ordered newest first.  For equal timestamps, the
    # earlier API position is the later revision, so reverse the API index
    # when building the ascending chronological order.
    ordered = sorted(by_id.values(), key=lambda item: (item[1].edited_at, -item[0]))
    return [edit for _, edit in ordered]


def _timeline_count_matches(issue: IssueData) -> bool:
    return issue.timeline_total_count is None or len(issue.timeline) == issue.timeline_total_count


def _edits_count_matches(issue: IssueData) -> bool:
    return issue.edits_total_count is None or len({edit.node_id for edit in issue.edits}) == (
        issue.edits_total_count
    )


def _edit_cap_reached(issue: IssueData) -> bool:
    return issue.edits_total_count is not None and issue.edits_total_count >= 100


def _body_text(body: str | None) -> str:
    # GitHub's null body means there is no body text.  Text versions use an
    # empty string so that null remains reserved for an explicit gap.
    return body if body is not None else ""
