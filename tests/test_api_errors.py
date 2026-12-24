from __future__ import annotations

import logging

import pytest
from sqlalchemy.engine import Engine

from issuesense.config import Settings
from issuesense.contracts import (
    IndexReadiness,
    IndexStatus,
    RetrievalResult,
    RetrieverName,
)
from tests.contract_fakes import FIXTURE_REPOSITORY, FakeRetriever
from tests.test_api_support import fixture_client, seed_fixture_issues

QUERY = "unique marker E4R7 that must not be echoed"


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (IndexStatus.MISSING, "index_missing"),
        (IndexStatus.INCOMPATIBLE, "index_incompatible"),
        (IndexStatus.LOADING, "index_loading"),
        (IndexStatus.MODEL_MISSING, "model_missing"),
    ],
)
def test_index_statuses_map_to_contract_error_codes(
    clean_db: Engine,
    test_settings: Settings,
    status: IndexStatus,
    code: str,
) -> None:
    seed_fixture_issues(clean_db)
    retriever = FakeRetriever(status=status)
    with fixture_client(clean_db, test_settings, retriever=retriever) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": QUERY},
        )
    assert response.status_code == 503
    payload = response.json()
    assert payload["api_version"] == "v1"
    assert payload["error"]["code"] == code
    assert payload["error"]["message"]
    assert payload["error"]["request_id"] == response.headers["x-request-id"]
    assert QUERY not in response.text


def test_invalid_request_is_422_invalid_request(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": QUERY, "limit": 500},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert QUERY not in response.text


def test_empty_query_is_422_empty_query(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "   "},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_query"


def test_query_too_long_is_413(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    marker = "q" * 20_001
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": marker},
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "query_too_long"
    assert marker not in response.text


def test_repository_not_found_is_404(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        search = client.post(
            "/api/v1/search",
            json={"repository": "example/absent", "query": QUERY},
        )
        issue = client.get("/api/v1/issues/example/absent/1")
        evidence = client.get("/api/v1/issues/example/absent/1/evidence")
    for response in (search, issue, evidence):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "repository_not_found"


def test_issue_not_found_is_404(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        issue = client.get("/api/v1/issues/example/widgets/99999")
        evidence = client.get("/api/v1/issues/example/widgets/99999/evidence")
    for response in (issue, evidence):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "issue_not_found"


class BrokenRetriever:
    @property
    def name(self) -> RetrieverName:
        return RetrieverName.BM25

    def readiness(self, repository: str) -> IndexReadiness:
        raise RuntimeError(f"unexpected internal failure containing {QUERY}")

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        raise AssertionError("search must not be reached")


def test_unexpected_failure_is_sanitized_internal_error(
    clean_db: Engine, test_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    seed_fixture_issues(clean_db)
    caplog.set_level(logging.DEBUG)
    with fixture_client(clean_db, test_settings, retriever=BrokenRetriever()) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": QUERY},
        )
    assert response.status_code == 500
    payload = response.json()
    assert payload["error"]["code"] == "internal_error"
    assert payload["error"]["message"] == "The server could not complete the request."
    assert payload["error"]["request_id"] == response.headers["x-request-id"]
    assert QUERY not in response.text
    assert "unexpected internal failure" not in response.text
    assert QUERY not in caplog.text
    assert "BrokenRetriever" not in response.text
    assert "Traceback" not in response.text


def test_unknown_route_and_wrong_method_use_error_response(
    clean_db: Engine, test_settings: Settings
) -> None:
    with fixture_client(clean_db, test_settings) as client:
        unknown = client.get("/api/v1/does-not-exist")
        wrong_method = client.get("/api/v1/search")
    for response in (unknown, wrong_method):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "invalid_request"
        assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
        assert response.headers["content-type"].startswith("application/json")


def test_route_parameter_validation_does_not_echo_input(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.get("/api/v1/issues/example/widgets/%3Cscript%3ESECRETNUM")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert "SECRETNUM" not in response.text
    assert "<script>" not in response.text
