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
    """Retry exhaustion left an unfinished sync resumable."""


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
