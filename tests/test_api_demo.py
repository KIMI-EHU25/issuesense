from __future__ import annotations

from fastapi.testclient import TestClient

from issuesense.api.demo import DEMO_REPOSITORY, build_demo_application


def test_demo_page_uses_invented_fixture_data_without_a_database_setup() -> None:
    app = build_demo_application()
    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        page = client.get("/")
        repositories = client.get("/api/v1/repositories").json()
        ready = client.get("/health/ready")
        search = client.post(
            "/api/v1/search",
            json={"repository": DEMO_REPOSITORY, "query": "widget", "limit": 3},
        )

    assert page.status_code == 200
    assert "IssueSense" in page.text
    assert repositories == [
        {
            "slug": DEMO_REPOSITORY,
            "issue_count": 8,
            "last_synced_at": "2025-01-01T00:00:00Z",
        }
    ]
    assert ready.status_code == 200
    assert ready.json()["ready"] is True
    assert {item["retriever"]: item["status"] for item in ready.json()["indexes"]} == {
        "dense": "ready",
        "bm25": "ready",
    }
    assert search.status_code == 200
    payload = search.json()
    assert payload["is_fixture"] is True
    assert payload["repository"] == DEMO_REPOSITORY
    assert payload["retriever"]["requested"] is None
    assert payload["retriever"]["used"] == "dense"
    assert [result["rank"] for result in payload["results"]] == [1, 2, 3]


def test_demo_issue_view_and_evidence_are_available_and_marked_invented() -> None:
    app = build_demo_application()
    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        detail = client.get("/api/v1/issues/example/widgets/1")
        evidence = client.get("/api/v1/issues/example/widgets/1/evidence")
        search = client.post(
            "/api/v1/search",
            json={"repository": DEMO_REPOSITORY, "query": "no match"},
        )

    assert detail.status_code == 200
    assert detail.json()["summary"]["title"] == "Widget cache is not cleared"
    assert "invented demo text" in detail.json()["body"]
    assert evidence.status_code == 200
    assert evidence.json()["availability"] == "complete"
    assert search.status_code == 200
    assert search.json()["is_fixture"] is True
    assert search.json()["results"] == []
