"""The real application shows stored evidence, not only what tests inject."""

from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from issuesense.api.__main__ import build_application
from issuesense.config import Settings
from tests.factories import T2, T4
from tests.test_evidence_support import (
    evidence_db,
    seed_issue,
    seed_link,
    seed_pull_request,
    seed_repository,
    seed_state,
)

__all__ = ["evidence_db"]


def test_the_started_application_reads_stored_evidence(
    evidence_db: Engine,
    test_settings: Settings,
) -> None:
    repository = seed_repository(evidence_db)
    issue = seed_issue(
        evidence_db,
        repository_id=repository,
        number=7,
        state="CLOSED",
        state_reason="COMPLETED",
        closed_at=T4,
    )
    seed_state(evidence_db, issue, last_closed_at=T4)
    pull_request = seed_pull_request(evidence_db, "PR_wired", number=8, merged_at=T2)
    seed_link(evidence_db, issue, pull_request)
    seed_link(
        evidence_db,
        issue,
        pull_request,
        source="closed_event",
        source_key="CE_wired",
        linked_at=T4,
    )
    settings = replace(test_settings, database_url=test_settings.test_database_url)
    with TestClient(build_application(settings), base_url="http://127.0.0.1") as client:
        answer = client.get("/api/v1/issues/astral-sh/uv/7/evidence").json()
    assert answer["availability"] == "complete"
    assert "closed_by_merged_pr" in answer["labels"]
    assert answer["items"][0]["pull_request"]["number"] == 8
