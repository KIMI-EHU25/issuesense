"""The real application shows stored evidence, not only what tests inject."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from issuesense.api import __main__ as server
from issuesense.api.__main__ import RELEASE_DENSE_SETTING, build_application
from issuesense.config import Settings
from issuesense.contracts import RetrieverName
from issuesense.embeddings.index import dense_index_config, index_key_for_config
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


def test_the_started_application_offers_both_methods_and_prefers_dense(
    evidence_db: Engine,
    test_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ISSUESENSE_MODELS_DIR", str(tmp_path))
    seed_repository(evidence_db)
    settings = replace(test_settings, database_url=test_settings.test_database_url)
    with TestClient(build_application(settings), base_url="http://127.0.0.1") as client:
        ready = client.get("/health/ready").json()
        answer = client.post(
            "/api/v1/search",
            json={"repository": "astral-sh/uv", "query": "lock file", "retriever": "dense"},
        ).json()
    methods = {entry["retriever"]: entry["status"] for entry in ready["indexes"]}
    assert methods["dense"] == "model_missing"
    assert "bm25" in methods
    assert "hybrid" not in methods
    assert answer["error"]["code"] == "model_missing"


def test_the_started_application_uses_dense_when_no_method_is_chosen(
    evidence_db: Engine,
    test_settings: Settings,
) -> None:
    settings = replace(test_settings, database_url=test_settings.test_database_url)
    context = build_application(settings).state.context
    assert context.default_retriever is RetrieverName.DENSE
    assert set(context.retrievers) == {RetrieverName.DENSE, RetrieverName.BM25}


def test_the_released_dense_setting_is_the_frozen_final_setting() -> None:
    final = json.loads(Path("eval/final-settings-r2b.json").read_text())
    config = dense_index_config(RELEASE_DENSE_SETTING, RELEASE_DENSE_SETTING.model_spec)
    assert index_key_for_config(config) == final["dense"]["index_key"]


def test_the_server_prints_its_address_before_it_starts(
    test_settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    printed_before: list[str] = []
    monkeypatch.setattr(server, "load_settings", lambda: test_settings)
    monkeypatch.setattr(
        "uvicorn.run", lambda *_a, **_k: printed_before.append(capsys.readouterr().out)
    )
    assert server.main() == 0
    assert printed_before == ["Open http://127.0.0.1:8010/ in a browser. Press Ctrl+C to stop.\n"]
