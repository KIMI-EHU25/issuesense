"""Collect the confirmation-audit claims from the current provider output."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sqlalchemy import select

from issuesense.config import load_settings
from issuesense.contracts import (
    PullRequestRelation,
    PullRequestState,
    ResolutionLabel,
)
from issuesense.db import make_engine
from issuesense.evidence.provider import StoredEvidenceProvider
from issuesense.models import Issue, IssueEvidenceState, Repository

HERE = Path(__file__).resolve().parent
REPOSITORY = sys.argv[1] if len(sys.argv) > 1 else "astral-sh/uv"
STEM = "uv" if REPOSITORY == "astral-sh/uv" else REPOSITORY.split("/")[-1]

CATEGORIES = (
    "closed_by_merged_pr",
    "related_merged_pr",
    "duplicate",
    "reopened",
)
LABELS = {
    "closed_by_merged_pr": ResolutionLabel.CLOSED_BY_MERGED_PR,
    "related_merged_pr": ResolutionLabel.RELATED_MERGED_PR,
    "duplicate": ResolutionLabel.DUPLICATE,
    "reopened": ResolutionLabel.REOPENED,
}


def _urls_for_merged_pr(evidence, *, closing_only: bool = False) -> list[str]:
    urls: list[str] = []
    for item in evidence.items:
        pr = item.pull_request
        if pr is None or pr.state is not PullRequestState.MERGED:
            continue
        if closing_only and pr.relation is not PullRequestRelation.CLOSING:
            continue
        if item.source_url not in urls:
            urls.append(item.source_url)
    return urls


def main() -> None:
    settings = load_settings()
    engine = make_engine(settings.database_url)
    owner, name = REPOSITORY.split("/", 1)
    with engine.connect() as connection:
        rows = connection.execute(
            select(
                Issue.number,
                Issue.node_id,
                Issue.url,
                Issue.state_reason,
                IssueEvidenceState.last_closed_at,
                IssueEvidenceState.last_reopened_at,
            )
            .join(Repository, Repository.id == Issue.repository_id)
            .outerjoin(IssueEvidenceState, IssueEvidenceState.issue_id == Issue.id)
            .where(Repository.owner == owner, Repository.name == name)
            .order_by(Issue.number)
        ).all()
    provider = StoredEvidenceProvider(
        engine,
        audited_repositories=("astral-sh/uv", REPOSITORY),
    )
    ids = [row.node_id for row in rows]
    evidence_by_id = {}
    for offset in range(0, len(ids), 500):
        evidence_by_id.update(provider.get_many(ids[offset : offset + 500]))

    claims: list[dict[str, object]] = []
    for number, node_id, issue_url, state_reason, last_closed, last_reopened in rows:
        evidence = evidence_by_id[node_id]
        labels = set(evidence.labels)
        for category in CATEGORIES:
            if LABELS[category] not in labels:
                continue
            row: dict[str, object] = {
                "issue": int(number),
                "category": category,
                "rule": category,
                "issue_url": issue_url,
                "source_url": issue_url,
            }
            if category == "closed_by_merged_pr":
                urls = _urls_for_merged_pr(evidence, closing_only=True)
                row["source_url"] = urls[0] if urls else issue_url
                row["source_urls"] = urls or [issue_url]
            elif category == "related_merged_pr":
                urls = _urls_for_merged_pr(evidence)
                row["source_url"] = urls[0] if urls else issue_url
                row["source_urls"] = urls or [issue_url]
            elif category == "duplicate":
                target = next(
                    (item.duplicate for item in evidence.items if item.duplicate is not None),
                    None,
                )
                row["source_urls"] = [issue_url]
                if target is not None:
                    row["duplicate_repository"] = target.repository
                    row["duplicate_number"] = target.number
            elif category == "reopened":
                row["source_urls"] = [issue_url]
                row["state_reason"] = state_reason
                row["last_reopened_at"] = (
                    last_reopened.isoformat() if last_reopened is not None else None
                )
            row["last_closed_at"] = last_closed.isoformat() if last_closed is not None else None
            claims.append(row)
    output = HERE / f"all_claims_{STEM}.jsonl"
    output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in claims))
    print(json.dumps({"repository": REPOSITORY, "claims": len(claims)}))


if __name__ == "__main__":
    main()
