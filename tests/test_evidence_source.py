from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from issuesense.errors import GraphQLResponseError, RepositoryNotFoundError
from issuesense.github.evidence_source import GraphQLEvidenceSource


class _FailingExecutor:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls: list[tuple[str, Mapping[str, object] | None]] = []

    def execute(
        self,
        query: str,
        variables: Mapping[str, object] | None = None,
    ) -> dict[str, Any]:
        self.calls.append((query, variables))
        raise self.error


def test_lookup_treats_a_missing_repository_as_no_pull_requests() -> None:
    executor = _FailingExecutor(RepositoryNotFoundError("The configured repository was not found"))
    source = GraphQLEvidenceSource(executor)
    result = source.fetch_pull_requests_by_number([("missing/repo", 1), ("missing/repo", 2)])
    assert result == {("missing/repo", 1): None, ("missing/repo", 2): None}
    assert len(executor.calls) == 3
    assert "issueOrPullRequest" in executor.calls[0][0]


def test_lookup_splits_a_missing_number_without_discarding_valid_ones() -> None:
    executor = _FailingExecutor(GraphQLResponseError(("NOT_FOUND",)))
    source = GraphQLEvidenceSource(executor)
    result = source.fetch_pull_requests_by_number([("astral-sh/uv", 1), ("astral-sh/uv", 2)])
    assert result == {("astral-sh/uv", 1): None, ("astral-sh/uv", 2): None}
    assert len(executor.calls) == 3
