from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.api.__main__ import HOST, PORT
from issuesense.config import Settings
from issuesense.contracts import (
    AuthorRole,
    CommentEvidence,
    CommentKind,
    EvidenceAvailability,
    EvidenceCategory,
    EvidenceItem,
    IssueEvidence,
    ResolutionLabel,
)
from issuesense.models import Issue
from tests.contract_fakes import FIXTURE_REPOSITORY
from tests.test_api_support import fixture_client, seed_fixture_issues

QUERY_MARKER = "E4R7_PRIVATE_QUERY_TEXT"
HOSTILE_TITLE = "<script>alert('title')</script>\x1b[31m\x07 & <b>x</b>"
HOSTILE_EXCERPT = "<img src=x onerror=alert(1)> javascript:alert(2)\x00\x1b[0m"
HOSTILE_URL = "javascript:alert('source')"


class HostileEvidence:
    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, IssueEvidence]:
        if "I_fixture_1" not in issue_node_ids:
            return {}
        item = EvidenceItem(
            category=EvidenceCategory.COMMENT,
            source_url=HOSTILE_URL,
            comment=CommentEvidence(
                node_id="IC_hostile",
                kind=CommentKind.UNCLASSIFIED,
                author_role=AuthorRole.OTHER,
                is_issue_author=False,
                created_at=datetime(2025, 1, 1, tzinfo=UTC),
                excerpt=HOSTILE_EXCERPT,
                excerpt_truncated=False,
            ),
        )
        return {
            "I_fixture_1": IssueEvidence(
                issue_node_id="I_fixture_1",
                availability=EvidenceAvailability.COMPLETE,
                labels=(ResolutionLabel.DOCUMENTED_WORKAROUND,),
                items=(item,),
                items_total=1,
                truncated=False,
                fetched_at=datetime(2025, 1, 1, tzinfo=UTC),
                rules_version="hostile-test",
            )
        }


def test_wrong_host_header_is_rejected(clean_db: Engine, test_settings: Settings) -> None:
    with fixture_client(clean_db, test_settings) as client:
        for host in (
            "evil.example",
            "127.0.0.1.evil.example",
            "127.0.0.2:8010",
            "localhost:8010.evil",
        ):
            response = client.get("/health/live", headers={"host": host})
            assert response.status_code == 422, host
            payload = response.json()
            assert payload["error"]["code"] == "invalid_request"
            assert payload["error"]["request_id"] == response.headers["x-request-id"]
            assert response.headers["x-content-type-options"] == "nosniff"


def test_allowed_hosts_localhost_and_loopback_are_accepted(
    clean_db: Engine, test_settings: Settings
) -> None:
    with fixture_client(clean_db, test_settings) as client:
        loopback = client.get("/health/live", headers={"host": "127.0.0.1:8010"})
        localhost = client.get("/health/live", headers={"host": "localhost:8010"})
    assert loopback.status_code == 200
    assert localhost.status_code == 200


def test_server_is_configured_for_loopback_only() -> None:
    assert HOST == "127.0.0.1"
    assert PORT == 8010


def test_oversized_body_is_rejected_before_parsing(
    clean_db: Engine, test_settings: Settings
) -> None:
    oversized = b"{not json " + b"x" * (200 * 1024)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            content=oversized,
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "query_too_long"
    assert error["message"] == "The request body is too large."
    assert "not json" not in response.text


def test_exactly_200_kb_body_is_not_rejected_by_the_size_guard(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    # Build a valid body padded to exactly 200 KiB with a JSON-visible field that
    # whitespace padding makes harmless. JSON allows arbitrary whitespace.
    prefix = b'{"repository":"' + FIXTURE_REPOSITORY.encode() + b'","query":"widget"}'
    padding = b" " * (200 * 1024 - len(prefix))
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            content=prefix + padding,
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 200


def test_security_headers_on_success_error_and_page(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        success = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget"},
        )
        failure = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": ""},
        )
        page = client.get("/")
    for response in (success, failure, page):
        assert response.headers["x-content-type-options"] == "nosniff"
        csp = response.headers["content-security-policy"]
        assert "script-src 'self'" in csp
        assert "default-src 'self'" in csp
        assert "unsafe-inline" not in csp
        assert "unsafe-eval" not in csp
        assert "frame-ancestors 'none'" in csp
        assert response.headers["x-request-id"]
        assert response.headers["referrer-policy"] == "no-referrer"


@pytest.mark.parametrize("origin", ["http://127.0.0.1:5183", "http://localhost:5183"])
def test_cors_allows_only_the_two_dev_origins(
    clean_db: Engine, test_settings: Settings, origin: str
) -> None:
    with fixture_client(clean_db, test_settings) as client:
        preflight = client.options(
            "/api/v1/search",
            headers={
                "origin": origin,
                "access-control-request-method": "POST",
                "access-control-request-headers": "content-type",
            },
        )
        response = client.get("/api/v1/repositories", headers={"origin": origin})
    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == origin
    assert "POST" in preflight.headers["access-control-allow-methods"]
    assert "content-type" in preflight.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in preflight.headers
    assert response.headers["access-control-allow-origin"] == origin


def test_cors_does_not_allow_other_origins(clean_db: Engine, test_settings: Settings) -> None:
    with fixture_client(clean_db, test_settings) as client:
        preflight = client.options(
            "/api/v1/search",
            headers={
                "origin": "http://evil.example",
                "access-control-request-method": "POST",
            },
        )
        response = client.get("/api/v1/repositories", headers={"origin": "http://evil.example"})
    assert "access-control-allow-origin" not in preflight.headers
    assert "access-control-allow-origin" not in response.headers


def test_query_text_never_appears_in_answers_or_logs(
    clean_db: Engine, test_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    seed_fixture_issues(clean_db)
    caplog.set_level(logging.DEBUG)
    query = f"widget cache {QUERY_MARKER}"
    with fixture_client(clean_db, test_settings) as client:
        success = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": query},
        )
        bad_limit = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": query, "limit": 0},
        )
        bad_json = client.post(
            "/api/v1/search",
            content=('{"repository":"example/widgets","query":"' + query + '",').encode(),
            headers={"content-type": "application/json"},
        )
        missing_repository = client.post(
            "/api/v1/search",
            json={"repository": "example/absent", "query": query},
        )
    for response in (success, bad_limit, bad_json, missing_repository):
        assert QUERY_MARKER not in response.text
    assert QUERY_MARKER not in caplog.text


def test_hostile_issue_title_is_returned_as_json_text_not_html(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with Session(clean_db) as session, session.begin():
        issue = session.scalar(select(Issue).where(Issue.node_id == "I_fixture_1"))
        assert issue is not None
        issue.title = HOSTILE_TITLE
        issue.body = HOSTILE_TITLE

    with fixture_client(clean_db, test_settings) as client:
        search = client.post(
            "/api/v1/search", json={"repository": FIXTURE_REPOSITORY, "query": "widget"}
        )
        detail = client.get("/api/v1/issues/example/widgets/1")
    assert search.status_code == 200
    assert search.headers["content-type"].startswith("application/json")
    body = search.json()
    returned_title = next(
        item["issue"]["title"] for item in body["results"] if item["issue"]["ref"]["number"] == 1
    )
    assert returned_title == HOSTILE_TITLE
    assert detail.json()["summary"]["title"] == HOSTILE_TITLE
    assert detail.json()["body"] == HOSTILE_TITLE
    assert "text/html" not in search.headers["content-type"]
    assert "text/html" not in detail.headers["content-type"]


def test_hostile_comment_and_javascript_url_are_returned_as_untrusted_data(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings, evidence_provider=HostileEvidence()) as client:
        search = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget", "limit": 1},
        )
        evidence = client.get("/api/v1/issues/example/widgets/1/evidence")
    assert search.status_code == 200
    item = search.json()["results"][0]["evidence"]["items"][0]
    assert item["source_url"] == HOSTILE_URL
    assert item["comment"]["excerpt"] == HOSTILE_EXCERPT
    assert evidence.json()["items"][0]["source_url"] == HOSTILE_URL
    # The API serves structured JSON; it never serves issue text as HTML.
    assert search.headers["content-type"].startswith("application/json")
