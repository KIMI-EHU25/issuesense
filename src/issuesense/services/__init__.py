"""Service layer for local search and stored evidence."""

from __future__ import annotations

from issuesense.services.errors import (
    MissingIssueDataError,
    UnknownIssueError,
    UnknownRepositoryError,
)
from issuesense.services.evidence import NotFetchedEvidenceProvider, not_fetched_evidence
from issuesense.services.search import DefaultSearchService

__all__ = [
    "DefaultSearchService",
    "MissingIssueDataError",
    "NotFetchedEvidenceProvider",
    "UnknownIssueError",
    "UnknownRepositoryError",
    "not_fetched_evidence",
]
