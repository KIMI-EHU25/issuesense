from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from issuesense.api import create_app
from issuesense.config import Settings
from issuesense.contracts import IndexStatus, RetrieverName
from issuesense.evaluation.bm25 import all_settings
from issuesense.evaluation.search import build_search_index
from issuesense.retrieval import BM25Retriever
from tests.contract_fakes import FIXTURE_REPOSITORY, FakeRetriever
from tests.test_api_support import (
    BASE_URL,
    fixture_client,
    seed_fixture_issues,
    seed_issues,
    settings_for,
)

SETTING = all_settings()[0]
SLUG = "example/widgets"


def test_live_endpoint_is_available_without_database(
    clean_db: Engine, test_settings: Settings
) -> None:
    with fixture_client(clean_db, test_settings) as client:
        response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json()["status"] == "live"
    assert response.json()["api_version"] == "v1"
    assert response.headers["x-request-id"]


def test_ready_endpoint_reports_ready_index(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.get("/health/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["api_version"] == "v1"
    assert payload["ready"] is True
    assert payload["database"] is True
    assert payload["indexes"] == [
        {
            "repository": FIXTURE_REPOSITORY,
            "retriever": "bm25",
            "status": "ready",
            "index_id": "fixture-index",
            "issue_count": None,
        }
    ]


def test_ready_when_each_repository_has_one_ready_method(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(
        clean_db,
        test_settings,
        retrievers={
            RetrieverName.BM25: FakeRetriever(),
            RetrieverName.DENSE: FakeRetriever(
                name=RetrieverName.DENSE, status=IndexStatus.MODEL_MISSING
            ),
        },
    ) as client:
        response = client.get("/health/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ready"] is True
    assert payload["database"] is True
    states = {(item["retriever"], item["status"]) for item in payload["indexes"]}
    assert states == {("bm25", "ready"), ("dense", "model_missing")}


def test_not_ready_when_any_configured_repository_has_no_ready_method(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(
        clean_db,
        test_settings,
        retrievers={
            RetrieverName.BM25: FakeRetriever(),
            RetrieverName.DENSE: FakeRetriever(
                name=RetrieverName.DENSE, status=IndexStatus.MODEL_MISSING
            ),
        },
        allowed_repositories=(FIXTURE_REPOSITORY, "example/other"),
    ) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    payload = response.json()
    assert payload["ready"] is False
    assert payload["database"] is True
    by_repository = {
        repository: {
            item["retriever"]: item["status"]
            for item in payload["indexes"]
            if item["repository"] == repository
        }
        for repository in (FIXTURE_REPOSITORY, "example/other")
    }
    assert by_repository[FIXTURE_REPOSITORY] == {
        "bm25": "ready",
        "dense": "model_missing",
    }
    assert by_repository["example/other"] == {
        "bm25": "missing",
        "dense": "missing",
    }


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (IndexStatus.MISSING, "index_missing"),
        (IndexStatus.INCOMPATIBLE, "index_incompatible"),
        (IndexStatus.LOADING, "index_loading"),
        (IndexStatus.MODEL_MISSING, "model_missing"),
    ],
)
def test_ready_endpoint_says_which_index_state_is_missing(
    clean_db: Engine,
    test_settings: Settings,
    status: IndexStatus,
    code: str,
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings, retriever=FakeRetriever(status=status)) as client:
        response = client.get("/health/ready")
        search = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget"},
        )
    assert response.status_code == 503
    payload = response.json()
    assert payload["ready"] is False
    assert payload["database"] is True
    assert payload["indexes"][0]["status"] == status.value
    assert search.status_code == 503
    assert search.json()["error"]["code"] == code


def test_database_down_and_back_without_restart(
    clean_db: Engine, test_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_fixture_issues(clean_db)
    state = {"down": True}
    original_connect = clean_db.connect

    def flaky_connect(*args: Any, **kwargs: Any) -> Any:
        if state["down"]:
            raise OperationalError("SELECT 1", {}, RuntimeError("database is down"))
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(clean_db, "connect", flaky_connect)
    with fixture_client(clean_db, test_settings) as client:
        live = client.get("/health/live")
        ready_down = client.get("/health/ready")
        search_down = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget"},
        )
        repositories_down = client.get("/api/v1/repositories")
        assert live.status_code == 200
        assert ready_down.status_code == 503
        assert ready_down.json()["ready"] is False
        assert ready_down.json()["database"] is False
        assert search_down.status_code == 503
        assert search_down.json()["error"]["code"] == "database_unavailable"
        assert repositories_down.status_code == 503
        assert repositories_down.json()["error"]["code"] == "database_unavailable"

        state["down"] = False
        ready_back = client.get("/health/ready")
        search_back = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget"},
        )
        assert ready_back.status_code == 200
        assert ready_back.json()["ready"] is True
        assert ready_back.json()["database"] is True
        assert search_back.status_code == 200
        assert search_back.json()["results"]


def test_database_down_is_not_ready_even_with_a_cached_ready_method(
    clean_db: Engine, test_settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seed_issues(clean_db, SLUG, 2)
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    build_search_index(clean_db, SLUG, SETTING, index_root=tmp_path)
    app = create_app(
        settings_for(test_settings, (SLUG,)),
        engine=clean_db,
        retrievers={RetrieverName.BM25: retriever},
    )
    with TestClient(app, base_url=BASE_URL) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True
        assert ready.json()["indexes"][0]["status"] == "ready"

        def database_is_down(*args: Any, **kwargs: Any) -> Any:
            raise OperationalError("SELECT 1", {}, RuntimeError("database is down"))

        monkeypatch.setattr(clean_db, "connect", database_is_down)
        lost = client.get("/health/ready")
        body = lost.json()

    assert lost.status_code == 503
    assert body["database"] is False
    assert body["ready"] is False
    # The cached method still reports its own state; it cannot override the DB.
    assert body["indexes"][0]["status"] == "ready"


def test_application_restart_still_serves_search(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        first = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget"},
        )
    with fixture_client(clean_db, test_settings) as client:
        second = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget"},
        )
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["results"] == second.json()["results"]


def test_start_with_missing_index_recovers_without_restart(
    clean_db: Engine, test_settings: Settings, tmp_path: Path
) -> None:
    refs = seed_issues(clean_db, SLUG, 3)
    assert len(refs) == 3
    retriever = BM25Retriever(clean_db, index_root=tmp_path, setting=SETTING)
    app = create_app(
        settings_for(test_settings, (SLUG,)),
        engine=clean_db,
        retrievers={RetrieverName.BM25: retriever},
    )
    with TestClient(app, base_url=BASE_URL) as client:
        live = client.get("/health/live")
        ready_missing = client.get("/health/ready")
        search_missing = client.post("/api/v1/search", json={"repository": SLUG, "query": "issue"})
        assert live.status_code == 200
        assert ready_missing.status_code == 503
        assert ready_missing.json()["database"] is True
        assert ready_missing.json()["indexes"][0]["status"] == "missing"
        assert search_missing.status_code == 503
        assert search_missing.json()["error"]["code"] == "index_missing"

        build_search_index(clean_db, SLUG, SETTING, index_root=tmp_path)

        ready = client.get("/health/ready")
        search = client.post("/api/v1/search", json={"repository": SLUG, "query": "issue"})
        assert ready.status_code == 200
        payload = ready.json()
        assert payload["ready"] is True
        assert payload["indexes"][0]["status"] == "ready"
        assert payload["indexes"][0]["issue_count"] == 3
        assert payload["indexes"][0]["index_id"]
        assert search.status_code == 200
        body = search.json()
        assert len(body["results"]) == 3
        assert body["is_fixture"] is False
        assert body["evidence_available"] is False
        assert body["results"][0]["evidence"]["availability"] == "not_fetched"
        assert body["results"][0]["evidence"]["labels"] == ["not_checked"]
