"""Invented data and simple stand-ins for contract v1. Never real results.

Use these to build one component before the others exist. Every response made
from them has ``is_fixture=True``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from issuesense.contracts import (
    EvidenceAvailability,
    IndexReadiness,
    IndexStatus,
    IssueEvidence,
    IssueRef,
    IssueSummary,
    RankedIssue,
    ResolutionLabel,
    RetrievalResult,
    RetrieverName,
    RetrieverUnavailableError,
    SearchResponse,
)

FIXTURE = Path(__file__).parent / "fixtures" / "contract_v1" / "search_response.json"
FIXTURE_REPOSITORY = "example/widgets"


def fixture_response() -> SearchResponse:
    return SearchResponse.model_validate(json.loads(FIXTURE.read_text(encoding="utf-8")))


class FakeRetriever:
    """Returns the fixture issues in fixture order, or a chosen unavailable state."""

    def __init__(
        self,
        name: RetrieverName = RetrieverName.BM25,
        status: IndexStatus = IndexStatus.READY,
    ) -> None:
        self._name = name
        self._status = status

    @property
    def name(self) -> RetrieverName:
        return self._name

    def readiness(self, repository: str) -> IndexReadiness:
        known = repository == FIXTURE_REPOSITORY
        return IndexReadiness(
            repository=repository,
            retriever=self._name,
            status=self._status if known else IndexStatus.MISSING,
            index_id="fixture-index" if known else None,
        )

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        readiness = self.readiness(repository)
        if readiness.status is not IndexStatus.READY:
            raise RetrieverUnavailableError(readiness)
        refs: list[IssueRef] = [result.issue.ref for result in fixture_response().results]
        if query == "no match":
            refs = []
        return RetrievalResult(
            index_id="fixture-index",
            items=tuple(
                RankedIssue(issue=ref, rank=rank, retriever=self._name)
                for rank, ref in enumerate(refs[:limit], start=1)
            ),
        )


class FakeEvidenceProvider:
    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, IssueEvidence]:
        known = {r.issue.ref.node_id: r.evidence for r in fixture_response().results}
        return {
            node_id: known.get(
                node_id,
                IssueEvidence(
                    issue_node_id=node_id,
                    availability=EvidenceAvailability.NOT_FETCHED,
                    labels=(ResolutionLabel.NOT_CHECKED,),
                    rules_version="fixture",
                ),
            )
            for node_id in issue_node_ids
        }


def fixture_summaries() -> dict[str, IssueSummary]:
    return {result.issue.ref.node_id: result.issue for result in fixture_response().results}
