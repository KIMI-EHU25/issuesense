"""UTC datetime helpers shared by GraphQL parsing and persistence."""

from __future__ import annotations

from datetime import UTC, datetime

from issuesense.errors import GitHubSchemaError


def parse_github_datetime(value: object, *, field: str) -> datetime:
    if not isinstance(value, str):
        raise GitHubSchemaError(f"GitHub schema mismatch: {field} is not a timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GitHubSchemaError(f"GitHub schema mismatch: {field} is not a timestamp") from exc
    if parsed.tzinfo is None:
        raise GitHubSchemaError(f"GitHub schema mismatch: {field} has no timezone")
    return parsed.astimezone(UTC)


def format_github_datetime(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def canonical_timestamp(value: datetime | None) -> str | None:
    return format_github_datetime(value) if value is not None else None
