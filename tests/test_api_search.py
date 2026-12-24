from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from sqlalchemy.engine import Engine

from issuesense.config import Settings
from issuesense.contracts import IssueEvidence
from tests.contract_fakes import FIXTURE_REPOSITORY, fixture_response
from tests.test_api_support import (
    ListedRetriever,
    fixture_client,
    query_count,
    seed_fixture_issues,
    seed_issues,
)


def test_repositories_endpoint_lists_stored_repositories(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.get("/api/v1/repositories")
    assert response.status_code == 200
    assert response.headers["x-request-id"]
    payload = response.json()
    assert isinstance(payload, list)
    assert payload == [
        {
            "slug": FIXTURE_REPOSITORY,
            "issue_count": 8,
            "last_synced_at": None,
        }
    ]


def test_search_returns_fixture_results_and_evidence(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget cache is not cleared"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["repository"] == FIXTURE_REPOSITORY
    assert [result["rank"] for result in payload["results"]] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert payload["results"][0]["issue"]["title"] == "Widget cache is not cleared"
    assert payload["results"][0]["evidence"]["labels"] == ["closed_by_merged_pr"]
    assert payload["results"][0]["evidence"]["availability"] == "complete"
    assert payload["retriever"] == {
        "requested": None,
        "used": "bm25",
        "index_id": "fixture-index",
        "fallback_reason": None,
    }
    assert payload["evidence_available"] is True
    assert payload["is_fixture"] is True
    assert payload["query_truncated"] is False
    for field in ("total_ms", "retrieval_ms", "evidence_ms"):
        assert payload["timing"][field] >= 0


def test_search_limit_is_passed_to_the_retriever(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget", "limit": 3},
        )
    assert response.status_code == 200
    payload = response.json()
    assert [result["rank"] for result in payload["results"]] == [1, 2, 3]


def test_empty_and_whitespace_only_queries_are_empty_query(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        for query in ("", " ", "   \t\n  "):
            response = client.post(
                "/api/v1/search",
                json={"repository": FIXTURE_REPOSITORY, "query": query},
            )
            assert response.status_code == 422
            error = response.json()["error"]
            assert error["code"] == "empty_query"
            assert error["request_id"] == response.headers["x-request-id"]
            assert "message" in error


def test_query_of_exactly_20000_characters_is_accepted(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    query = "a" * 20_000
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": query},
        )
    assert response.status_code == 200
    assert response.json()["results"]


def test_query_of_20001_characters_is_query_too_long(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    query = "z" * 20_001
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": query},
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "query_too_long"
    assert query not in response.text


def test_unknown_repository_returns_repository_not_found(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": "example/unknown-repository", "query": "widget"},
        )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "repository_not_found"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "widget",
        {"query": "widget"},
        {"repository": "not-a-slug", "query": "widget"},
        {"repository": "example/widgets/extra", "query": "widget"},
        {"repository": FIXTURE_REPOSITORY},
        {"repository": FIXTURE_REPOSITORY, "query": 42},
        {"repository": FIXTURE_REPOSITORY, "query": "widget", "limit": 0},
        {"repository": FIXTURE_REPOSITORY, "query": "widget", "limit": 51},
        {"repository": FIXTURE_REPOSITORY, "query": "widget", "limit": "10"},
        {"repository": FIXTURE_REPOSITORY, "query": "widget", "limit": True},
        {"repository": FIXTURE_REPOSITORY, "query": "widget", "retriever": "magic"},
        {"repository": FIXTURE_REPOSITORY, "query": "widget", "retriever": 4},
        {"repository": FIXTURE_REPOSITORY, "query": "widget", "extra": 1},
    ],
)
def test_invalid_search_payload_is_invalid_request(
    clean_db: Engine, test_settings: Settings, payload: object
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post("/api/v1/search", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_malformed_json_and_wrong_content_type_are_invalid_request(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        broken = client.post(
            "/api/v1/search",
            content=b'{"repository": "example/widgets", "query": "SECRET_BROKEN',
            headers={"content-type": "application/json"},
        )
        wrong_type = client.post(
            "/api/v1/search",
            content=b"query=SECRET_TEXT",
            headers={"content-type": "text/plain"},
        )
    for response in (broken, wrong_type):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "invalid_request"
        assert "SECRET" not in response.text


def test_issue_detail_returns_body_and_summary(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.get("/api/v1/issues/example/widgets/1")
    assert response.status_code == 200
    detail = response.json()
    assert detail["summary"]["ref"] == {
        "node_id": "I_fixture_1",
        "repository": "example/widgets",
        "number": 1,
    }
    assert detail["summary"]["title"] == "Widget cache is not cleared"
    assert detail["summary"]["state"] == "CLOSED"
    assert detail["summary"]["state_reason"] == "COMPLETED"
    assert detail["summary"]["labels"] == ["bug"]
    assert detail["body"] == "Body for Widget cache is not cleared"
    assert detail["body_truncated"] is False


def test_issue_detail_and_evidence_not_found(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        missing_issue = client.get("/api/v1/issues/example/widgets/999")
        missing_repository = client.get("/api/v1/issues/example/unknown/1")
        bad_number = client.get("/api/v1/issues/example/widgets/not-a-number")
        zero_number = client.get("/api/v1/issues/example/widgets/0")
        missing_evidence_issue = client.get("/api/v1/issues/example/widgets/999/evidence")
        missing_evidence_repository = client.get("/api/v1/issues/example/unknown/1/evidence")
    assert missing_issue.status_code == 404
    assert missing_issue.json()["error"]["code"] == "issue_not_found"
    assert missing_repository.status_code == 404
    assert missing_repository.json()["error"]["code"] == "repository_not_found"
    assert bad_number.status_code == 422
    assert bad_number.json()["error"]["code"] == "invalid_request"
    assert zero_number.status_code == 422
    assert zero_number.json()["error"]["code"] == "invalid_request"
    assert missing_evidence_issue.status_code == 404
    assert missing_evidence_issue.json()["error"]["code"] == "issue_not_found"
    assert missing_evidence_repository.status_code == 404
    assert missing_evidence_repository.json()["error"]["code"] == "repository_not_found"


def test_issue_evidence_returns_provider_value(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    expected = {result.issue.ref.node_id: result.evidence for result in fixture_response().results}[
        "I_fixture_1"
    ]
    with fixture_client(clean_db, test_settings) as client:
        response = client.get("/api/v1/issues/example/widgets/1/evidence")
    assert response.status_code == 200
    assert IssueEvidence.model_validate(response.json()) == expected


def test_missing_evidence_provider_reports_not_fetched(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings, evidence_provider=None) as client:
        search = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget cache"},
        )
        evidence = client.get("/api/v1/issues/example/widgets/1/evidence")
    assert search.status_code == 200
    body = search.json()
    assert body["evidence_available"] is False
    for result in body["results"]:
        assert result["evidence"]["availability"] == "not_fetched"
        assert result["evidence"]["labels"] == ["not_checked"]
    assert evidence.status_code == 200
    assert evidence.json()["availability"] == "not_fetched"
    assert evidence.json()["labels"] == ["not_checked"]


class RaisingEvidence:
    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, IssueEvidence]:
        raise RuntimeError("evidence provider failed with SECRET_PAYLOAD")


def test_failing_evidence_provider_keeps_search_results(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings, evidence_provider=RaisingEvidence()) as client:
        search = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget cache"},
        )
        evidence = client.get("/api/v1/issues/example/widgets/1/evidence")
    assert search.status_code == 200
    body = search.json()
    assert body["evidence_available"] is False
    assert len(body["results"]) == 8
    assert {result["evidence"]["availability"] for result in body["results"]} == {"not_fetched"}
    assert "SECRET_PAYLOAD" not in search.text
    assert evidence.status_code == 200
    assert evidence.json()["availability"] == "failed"
    assert evidence.json()["labels"] == ["not_checked"]


def test_evidence_truncation_is_stated_in_the_search_response(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget"},
        )
    result = next(item for item in response.json()["results"] if item["rank"] == 5)
    assert result["evidence"]["truncated"] is True
    assert result["evidence"]["items_total"] == 7
    assert len(result["evidence"]["items"]) == 1


def test_search_special_characters_and_sql_like_query(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    query = "'; DROP TABLE issue; -- <script>alert('q')</script> %_ \u0000"
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": query},
        )
        repositories = client.get("/api/v1/repositories")
    assert response.status_code == 200
    assert response.json()["results"]
    assert query not in response.text
    assert repositories.status_code == 200
    assert repositories.json()[0]["issue_count"] == 8


def test_page_root_serves_html_when_built(
    clean_db: Engine, test_settings: Settings, tmp_path: Path
) -> None:
    static = tmp_path / "static"
    assets = static / "assets"
    assets.mkdir(parents=True)
    (static / "index.html").write_text("<!doctype html><html><body>page</body></html>")
    (assets / "x.js").write_text("console.log('x')")
    with fixture_client(clean_db, test_settings, static_dir=static) as client:
        page = client.get("/")
        asset = client.get("/assets/x.js")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "page" in page.text
    assert asset.status_code == 200
    assert asset.text == "console.log('x')"


def test_large_result_set_uses_constant_queries(clean_db: Engine, test_settings: Settings) -> None:
    counts: list[int] = []
    for count in (10, 50):
        refs = seed_issues(clean_db, count=count, number_start=1000 + count * 100)
        retriever = ListedRetriever(refs)
        with fixture_client(clean_db, test_settings, retriever=retriever) as client:
            with query_count(clean_db) as counter:
                response = client.post(
                    "/api/v1/search",
                    json={
                        "repository": FIXTURE_REPOSITORY,
                        "query": "widget",
                        "limit": count,
                    },
                )
            assert response.status_code == 200
            assert len(response.json()["results"]) == count
            counts.append(counter.count)
    # One repository lookup and one issue batch query, for either result count.
    assert counts == [2, 2]
