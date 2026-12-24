"""Committed-freeze guard for the three R6 final repositories."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from issuesense.errors import IssueSenseError

FINAL_REPOSITORIES = frozenset({"microsoft/playwright", "vitejs/vite", "pydantic/pydantic"})
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "eval" / "protocol-r6.md"
DEFAULT_FREEZE_RECORD = Path(__file__).resolve().parents[1] / "eval" / "r6-freeze.json"
HEX_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class R6FreezeError(IssueSenseError):
    """The final repositories are not covered by a valid freeze record."""


def protocol_sha256() -> str:
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def guard_repositories(
    repositories: Iterable[str], freeze_record: Path | str | None = None
) -> dict[str, Any] | None:
    """Refuse a final repository unless a complete approved freeze record exists."""

    wanted = set(repositories)
    final = sorted(wanted & FINAL_REPOSITORIES)
    if not final:
        return None
    path = Path(freeze_record) if freeze_record is not None else DEFAULT_FREEZE_RECORD
    if not path.is_file():
        raise R6FreezeError(
            "R6 final repositories require a committed freeze record; refusing: " + ", ".join(final)
        )
    try:
        record: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise R6FreezeError("the R6 freeze record is unreadable") from exc
    if not isinstance(record, dict):
        raise R6FreezeError("the R6 freeze record is invalid")
    if record.get("schema") != "issuesense-r6-freeze-v1":
        raise R6FreezeError("the R6 freeze record schema is not approved")
    if record.get("protocol_sha256") != protocol_sha256():
        raise R6FreezeError("the R6 freeze record does not contain this protocol's SHA-256")
    code_commit = record.get("code_commit")
    if not isinstance(code_commit, str) or not HEX_COMMIT.fullmatch(code_commit):
        raise R6FreezeError("the R6 freeze record does not contain a code commit")
    approval = record.get("approval")
    if not isinstance(approval, dict) or not all(
        isinstance(approval.get(key), str) and approval[key].strip()
        for key in ("manager", "advisor", "date")
    ):
        raise R6FreezeError("the R6 freeze record does not contain the approval")
    return record


__all__ = [
    "DEFAULT_FREEZE_RECORD",
    "FINAL_REPOSITORIES",
    "PROTOCOL_PATH",
    "R6FreezeError",
    "guard_repositories",
    "protocol_sha256",
]
