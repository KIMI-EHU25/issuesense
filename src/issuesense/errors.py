"""Sanitized application errors.

Exception messages describe categories only.  They never contain credentials,
request headers, raw API responses, or issue text.
"""

from __future__ import annotations


class IssueSenseError(Exception):
    """Base class for expected IssueSense failures."""


class ConfigurationError(IssueSenseError):
    """The local configuration is missing or invalid."""


class IngestBusyError(IssueSenseError):
    """Another ingestion process already owns the repository lock."""


class IngestPausedError(IssueSenseError):
    """Retry exhaustion left an unfinished sync resumable.

    ``run_id`` is the paused run, or None if this call had not reached a run.
    """

    def __init__(self, message: str, run_id: int | None = None) -> None:
        self.run_id = run_id
        super().__init__(message)


class IngestFailedError(IssueSenseError):
    """An import stopped at an unexpected error; the message has safe facts only."""

    def __init__(
        self,
        repository: str,
        category: str,
        *,
        run_id: int | None = None,
        issue_number: int | None = None,
    ) -> None:
        self.repository = repository
        self.category = category
        self.run_id = run_id
        self.issue_number = issue_number
        place = f" at issue {issue_number}" if issue_number is not None else ""
        run = f", import run {run_id}" if run_id is not None else ""
        super().__init__(
            f"the import of {repository} stopped{place}: {category}{run}. "
            "Nothing of the page in work was stored, earlier pages stay stored. "
            "Fix the cause, then import again"
        )


class IssueIsolationError(IssueSenseError):
    """A failing page could not be reduced to an identified single issue."""


class AuthenticationError(IssueSenseError):
    """No usable GitHub credential is available."""


class GitHubFatalError(IssueSenseError):
    """A GitHub error that must stop the operation immediately."""


class PermissionDeniedError(GitHubFatalError):
    """The credential does not have the required GitHub permission."""


class RepositoryNotFoundError(GitHubFatalError):
    """The allow-listed GitHub repository could not be resolved."""


class InvalidCursorError(GitHubFatalError):
    """A pagination cursor was rejected by GitHub."""


class RetryLimitError(IssueSenseError):
    """A request still failed after the permitted number of attempts."""


class GitHubRequestError(IssueSenseError):
    """A non-retryable GitHub HTTP or response failure."""


class TransportError(IssueSenseError):
    """A network-level request failure before an HTTP response was received."""


class GitHubSchemaError(IssueSenseError):
    """The GraphQL response shape did not match the fields IssueSense needs."""


class GraphQLResponseError(IssueSenseError):
    """GitHub returned a GraphQL errors array without a fatal category."""

    def __init__(
        self,
        error_types: tuple[str, ...],
        issue_number: int | None = None,
    ) -> None:
        self.error_types = error_types
        self.issue_number = issue_number
        label = ", ".join(error_types) if error_types else "UNKNOWN"
        super().__init__(f"GitHub GraphQL returned errors: {label}")

    @property
    def error_type(self) -> str:
        return self.error_types[0] if self.error_types else "UNKNOWN"
