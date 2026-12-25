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
            json={"repository": DEMO_REPOSITORY, "query": "widget", "limit": 50},
        )

    assert page.status_code == 200
    assert "IssueSense" in page.text
    assert repositories == [
        {
            "slug": DEMO_REPOSITORY,
            "issue_count": 7,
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
    assert [result["rank"] for result in payload["results"]] == list(range(1, 8))
    assert {item["issue_count"] for item in ready.json()["indexes"]} == {7}

    allowed = {
        "closed_by_merged_pr",
        "related_merged_pr",
        "duplicate",
        "reopened",
        "closed_without_verified_fix",
        "open_without_evidence",
        "not_checked",
    }
    labels = {label for result in payload["results"] for label in result["evidence"]["labels"]}
    assert labels == allowed  # nothing the Beta switches off is in this demo


def test_demo_labels_do_not_use_switched_off_comment_kinds() -> None:
    app = build_demo_application()
    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": DEMO_REPOSITORY, "query": "widget", "limit": 50},
        )
    assert response.status_code == 200
    payload = response.json()
    labels = {label for result in payload["results"] for label in result["evidence"]["labels"]}
    switched_off = {
        "fix_reported_by_team",
        "documented_workaround",
        "documented_explanation",
        "declined",
    }
    assert labels.isdisjoint(switched_off)
    comments = [
        item["comment"]
        for result in payload["results"]
        for item in result["evidence"].get("items", [])
        if item.get("comment")
    ]
    assert comments
    assert {comment["kind"] for comment in comments} == {"unclassified"}
    unchecked = next(
        result
        for result in payload["results"]
        if "closed_without_verified_fix" in result["evidence"]["labels"]
    )
    assert any(item.get("comment") for item in unchecked["evidence"].get("items", []))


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
    assert detail.json()["summary"]["title"] == "Widget cache is kept after the reset command"
    assert "invented demo text" in detail.json()["body"]
    assert evidence.status_code == 200
    assert evidence.json()["availability"] == "complete"
    assert search.status_code == 200
    assert search.json()["is_fixture"] is True
    assert search.json()["results"] == []
