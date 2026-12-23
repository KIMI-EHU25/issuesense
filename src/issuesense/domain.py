"""Shared enumerated domain values."""

from enum import StrEnum


class RecoveryStatus(StrEnum):
    UNCHANGED = "unchanged"
    RECOVERED = "recovered"
    INCOMPLETE = "incomplete"
    UNAVAILABLE = "unavailable"


class TextField(StrEnum):
    TITLE = "title"
    BODY = "body"


class TextSource(StrEnum):
    CURRENT = "current"
    EDIT = "edit"
    RENAME = "rename"


class LinkSource(StrEnum):
    ISSUE_DUPLICATE_OF = "issue_duplicate_of"
    MARKED_AS_DUPLICATE_EVENT = "marked_as_duplicate_event"
    UNMARKED_AS_DUPLICATE_EVENT = "unmarked_as_duplicate_event"
    CLOSED_EVENT_DUPLICATE_OF = "closed_event_duplicate_of"


class MarkerRole(StrEnum):
    ISSUE_AUTHOR = "issue_author"
    OTHER_USER = "other_user"
    BOT = "bot"
    UNKNOWN = "unknown"


class TargetKind(StrEnum):
    ISSUE = "issue"
    MISSING = "missing"
    NOT_ISSUE = "not_issue"


class UpstreamStatus(StrEnum):
    PRESENT = "present"
    TRANSFERRED = "transferred"
    NOT_ACCESSIBLE = "not_accessible"
