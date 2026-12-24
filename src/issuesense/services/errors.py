"""Expected service failures that the API maps to contract error codes."""

from __future__ import annotations

from issuesense.errors import IssueSenseError


class UnknownRepositoryError(IssueSenseError):
    """The requested repository is not stored."""


class UnknownIssueError(IssueSenseError):
    """The requested repository exists but the issue number does not."""


class MissingIssueDataError(IssueSenseError):
    """A retriever ranked an issue that the repository cannot return."""

    def __init__(self) -> None:
        super().__init__("A ranked issue is missing from the repository data")
