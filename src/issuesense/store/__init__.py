"""Read-only database access for the local API."""

from __future__ import annotations

from issuesense.store.issues import SqlIssueRepository

__all__ = ["SqlIssueRepository"]
