"""Committed-freeze guard for the three R6 final repositories."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from issuesense.errors import IssueSenseError

FINAL_REPOSITORIES = frozenset({"microsoft/playwright", "vitejs/vite", "pydantic/pydantic"})
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "eval" / "protocol-r6.md"
DEFAULT_FREEZE_RECORD = Path(__file__).resolve().parents[1] / "eval" / "r6-protocol-freeze.json"
HEX_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class R6FreezeError(IssueSenseError):
    """The final repositories are not covered by a valid freeze record."""


def protocol_sha256() -> str:
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def guard_repositories(
    repositories: Iterable[str], protocol_freeze: Path | str | None = None
) -> dict[str, Any] | None:
    """Refuse a final repository unless the protocol freeze is valid.

    The two-record scoring guard is in :mod:`r6_freeze`; this compatibility
    helper covers the acquisition/dataset side only.
    """

    if not set(repositories) & FINAL_REPOSITORIES:
        return None
    from r6_freeze import validate_protocol_freeze

    return validate_protocol_freeze(protocol_freeze)


__all__ = [
    "DEFAULT_FREEZE_RECORD",
    "FINAL_REPOSITORIES",
    "PROTOCOL_PATH",
    "R6FreezeError",
    "guard_repositories",
    "protocol_sha256",
]
