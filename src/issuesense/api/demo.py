"""A quick look at the real page with invented fixture data only.

Run from the repository root with ``uv run python -m issuesense.api.demo``.
This server needs no GitHub token, database, model or network. Every response
is marked ``is_fixture`` and the page shows its "Test data" banner.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from issuesense.api.app import AppContext, create_app
from issuesense.config import Settings
from issuesense.contracts import (
    IndexReadiness,
    IndexStatus,
    IssueDetail,
    IssueEvidence,
    IssueSummary,
    RepositorySummary,
    Retriever,
    RetrieverName,
    SearchRequest,
    SearchResponse,
)
from issuesense.services.errors import UnknownIssueError, UnknownRepositoryError

DEMO_REPOSITORY = "example/widgets"
DEMO_PORT = 8010
DEMO_FIXTURE = Path(__file__).with_name("demo_search_response.json")


def _fixture() -> SearchResponse:
    return SearchResponse.model_validate(json.loads(DEMO_FIXTURE.read_text(encoding="utf-8")))


def _demo_body(summary: IssueSummary) -> str:
    return (
        f"This is invented demo text for issue #{summary.ref.number}.\n"
        "Nothing here comes from GitHub, a database, or a real project.\n\n"
        "Example command for the code display:\n"
        "```sh\nwidget --version\n```\n"
    )


class DemoRepository:
    """The three repository reads the API needs, without a database."""

    def __init__(self) -> None:
        self._response = _fixture()
        self._details = {
            result.issue.ref.number: IssueDetail(
                summary=result.issue,
                body=_demo_body(result.issue),
                body_truncated=False,
            )
            for result in self._response.results
        }

    def repositories(self) -> list[RepositorySummary]:
        return [
            RepositorySummary(
                slug=DEMO_REPOSITORY,
                issue_count=len(self._response.results),
                last_synced_at=datetime(2025, 1, 1, tzinfo=UTC),
            )
        ]

    def get(self, repository: str, number: int) -> IssueDetail | None:
        if repository != DEMO_REPOSITORY:
            return None
        return self._details.get(number)


class DemoSearchService:
    """Serve the invented search response and evidence without any retrieval."""

    def __init__(self) -> None:
        self._response = _fixture()
        self._evidence = {
            result.issue.ref.node_id: result.evidence for result in self._response.results
        }

    def search(self, request: SearchRequest) -> SearchResponse:
        if request.repository != DEMO_REPOSITORY:
            raise UnknownRepositoryError(request.repository)
        used = request.retriever or RetrieverName.DENSE
        results = () if request.query.strip().lower() == "no match" else self._response.results
        return self._response.model_copy(
            update={
                "results": results[: request.limit],
                "retriever": self._response.retriever.model_copy(
                    update={
                        "requested": request.retriever,
                        "used": used,
                        "index_id": f"demo-{used.value}-index",
                    }
                ),
            }
        )

    def evidence_for(self, node_id: str) -> IssueEvidence:
        evidence = self._evidence.get(node_id)
        if evidence is None:
            raise UnknownIssueError(node_id)
        return evidence


class DemoRetriever:
    """Report both methods ready for the invented repository; it never ranks."""

    def __init__(self, name: RetrieverName) -> None:
        self._name = name

    @property
    def name(self) -> RetrieverName:
        return self._name

    def readiness(self, repository: str) -> IndexReadiness:
        known = repository == DEMO_REPOSITORY
        return IndexReadiness(
            repository=repository,
            retriever=self._name,
            status=IndexStatus.READY if known else IndexStatus.MISSING,
            index_id=f"demo-{self._name.value}-index" if known else None,
            issue_count=len(_fixture().results) if known else None,
        )

    def search(self, repository: str, query: str, *, limit: int) -> Any:
        raise AssertionError("the demo service does not call retriever.search")


def _demo_engine() -> Engine:
    # The readiness endpoint asks the engine whether its database answers. An
    # in-memory SQLite connection is enough and requires no setup or container.
    return create_engine("sqlite://", connect_args={"check_same_thread": False})


def build_demo_application() -> Any:
    """The real static page and API routes, backed only by fixture data."""

    settings = Settings(
        database_url="sqlite://",
        test_database_url="sqlite://",
        allowed_repositories=(DEMO_REPOSITORY,),
        incremental_overlap_seconds=300,
        evaluation_database_url="",
    )
    retrievers: dict[RetrieverName, Retriever] = {
        RetrieverName.DENSE: DemoRetriever(RetrieverName.DENSE),
        RetrieverName.BM25: DemoRetriever(RetrieverName.BM25),
    }
    app = create_app(
        settings,
        engine=_demo_engine(),
        retrievers=retrievers,
        default_retriever=RetrieverName.DENSE,
        is_fixture=True,
    )
    context = app.state.context
    assert isinstance(context, AppContext)
    app.state.context = replace(
        context,
        repository=cast(Any, DemoRepository()),
        service=cast(Any, DemoSearchService()),
    )
    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m issuesense.api.demo",
        description="Start the page with invented IssueSense fixture data only.",
    )
    parser.add_argument("--port", type=int, default=DEMO_PORT)
    args = parser.parse_args(argv)
    import uvicorn

    print("IssueSense quick look: invented data only; no GitHub, database, token or model.")
    print(f"Open http://127.0.0.1:{args.port}/ in a browser. Press Ctrl+C to stop.")
    uvicorn.run(
        build_demo_application(),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
