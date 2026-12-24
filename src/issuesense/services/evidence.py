"""The default evidence provider used before evidence extraction is connected.

It never invents labels or excerpts. Every issue is reported as not fetched,
which the page shows as "Evidence not checked".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from issuesense.contracts import (
    EvidenceAvailability,
    IssueEvidence,
    ResolutionLabel,
)

NOT_FETCHED_RULES_VERSION = "not-fetched"
PROVIDER_UNAVAILABLE_RULES_VERSION = "provider-unavailable"


def not_fetched_evidence(node_id: str) -> IssueEvidence:
    return IssueEvidence(
        issue_node_id=node_id,
        availability=EvidenceAvailability.NOT_FETCHED,
        labels=(ResolutionLabel.NOT_CHECKED,),
        items=(),
        items_total=0,
        truncated=False,
        fetched_at=None,
        rules_version=NOT_FETCHED_RULES_VERSION,
    )


def unavailable_evidence(node_id: str) -> IssueEvidence:
    """Evidence for a provider call that failed at request time."""

    return IssueEvidence(
        issue_node_id=node_id,
        availability=EvidenceAvailability.FAILED,
        labels=(ResolutionLabel.NOT_CHECKED,),
        items=(),
        items_total=0,
        truncated=False,
        fetched_at=None,
        rules_version=PROVIDER_UNAVAILABLE_RULES_VERSION,
    )


class NotFetchedEvidenceProvider:
    """Contract-shaped stand-in that honestly reports that nothing was fetched."""

    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, IssueEvidence]:
        return {node_id: not_fetched_evidence(node_id) for node_id in issue_node_ids}
