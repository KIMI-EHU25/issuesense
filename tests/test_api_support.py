"""Helpers shared by API, service and store tests."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.api import create_app
from issuesense.config import Settings
from issuesense.contracts import (
    IndexReadiness,
    IndexStatus,
    IssueRef,
    RankedIssue,
    RetrievalResult,
    Retriever,
    RetrieverName,
    RetrieverUnavailableError,
)
from issuesense.models import Issue, Repository
from issuesense.services.evidence import NotFetchedEvidenceProvider
from tests.contract_fakes import (
    FIXTURE_REPOSITORY,
    FakeEvidenceProvider,
    FakeRetriever,
    fixture_response,
)

T0 = datetime(2025, 1, 1, tzinfo=UTC)
T1 = datetime(2025, 1, 2, tzinfo=UTC)
T2 = datetime(2025, 2, 1, tzinfo=UTC)
BASE_URL = "http://127.0.0.1:8010"


def seed_repository(engine: Engine, slug: str = FIXTURE_REPOSITORY) -> int:
    owner, name = slug.split("/", 1)
    with Session(engine) as session, session.begin():
        existing = session.scalar(
            select(Repository).where(Repository.owner == owner, Repository.name == name)
        )
        if existing is not None:
            return existing.id
        repository = Repository(node_id=f"R_{owner}_{name}", owner=owner, name=name)
        session.add(repository)
        session.flush()
        return repository.id


def make_issue_row(
    repository_id: int,
    slug: str,
    number: int,
    *,
    node_id: str | None = None,
    title: str | None = None,
    body: str | None = None,
    state: str = "OPEN",
    state_reason: str | None = None,
    labels: Sequence[str] = (),
    url: str | None = None,
    created_at: datetime = T0,
    closed_at: datetime | None = None,
    details_complete: bool = True,
    body_recovery: str = "unchanged",
) -> Issue:
    return Issue(
        repository_id=repository_id,
        node_id=node_id if node_id is not None else f"I_seed_{slug.replace('/', '_')}_{number}",
        number=number,
        title=title if title is not None else f"Invented issue {number} about widgets",
        body=body,
        state=state,
        state_reason=state_reason,
        labels=list(labels),
        created_at=created_at,
        updated_at=T1,
        closed_at=closed_at,
        last_edited_at=None,
        url=url if url is not None else f"https://github.com/{slug}/issues/{number}",
        title_recovery="unchanged",
        body_recovery=body_recovery,
        content_digest=hashlib.sha256(f"{slug}:{number}".encode()).hexdigest(),
        upstream_status="present",
        details_complete=details_complete,
        last_seen_at=created_at,
    )


def seed_issues(
    engine: Engine,
    slug: str = FIXTURE_REPOSITORY,
    count: int = 1,
    *,
    number_start: int = 1,
    title_prefix: str = "Invented issue",
    labels: Sequence[str] = ("bug",),
    state: str = "OPEN",
) -> list[IssueRef]:
    repository_id = seed_repository(engine, slug)
    refs: list[IssueRef] = []
    with Session(engine) as session, session.begin():
        for offset in range(count):
            number = number_start + offset
            node_id = f"I_seed_{slug.replace('/', '_')}_{number}"
            session.add(
                make_issue_row(
                    repository_id,
                    slug,
                    number,
                    node_id=node_id,
                    title=f"{title_prefix} {number}",
                    body=f"Plain body for issue {number}",
                    state=state,
                    labels=labels,
                )
            )
            refs.append(IssueRef(node_id=node_id, repository=slug, number=number))
    return refs


def seed_fixture_issues(engine: Engine) -> None:
    """Seed rows matching tests/fixtures/contract_v1/search_response.json."""

    response = fixture_response()
    repository_id = seed_repository(engine, FIXTURE_REPOSITORY)
    with Session(engine) as session, session.begin():
        for result in response.results:
            summary = result.issue
            session.add(
                make_issue_row(
                    repository_id,
                    FIXTURE_REPOSITORY,
                    summary.ref.number,
                    node_id=summary.ref.node_id,
                    title=summary.title,
                    body=f"Body for {summary.title}",
                    state=summary.state.value,
                    state_reason=summary.state_reason,
                    labels=summary.labels,
                    url=summary.url,
                    created_at=summary.created_at,
                    closed_at=summary.closed_at,
                )
            )


def settings_for(settings: Settings, repositories: Sequence[str]) -> Settings:
    return replace(settings, allowed_repositories=tuple(repositories))


@contextmanager
def fixture_client(
    engine: Engine,
    settings: Settings,
    *,
    retriever: Retriever | None = None,
    retrievers: Mapping[RetrieverName, Retriever] | None = None,
    evidence_provider: Any = "default",
    default_retriever: RetrieverName = RetrieverName.BM25,
    allowed_repositories: Sequence[str] | None = None,
    is_fixture: bool = False,
    static_dir: Any = None,
) -> Iterator[TestClient]:
    """A TestClient on the allowed host with fixture retrieval by default."""

    resolved = dict(retrievers or {RetrieverName.BM25: retriever or FakeRetriever()})
    provider: Any = FakeEvidenceProvider() if evidence_provider == "default" else evidence_provider
    app = create_app(
        settings_for(settings, allowed_repositories or (FIXTURE_REPOSITORY,)),
        engine=engine,
        retrievers=resolved,
        default_retriever=default_retriever,
        evidence_provider=provider,
        is_fixture=is_fixture,
        static_dir=static_dir,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        yield client


class EmptyEvidenceProvider:
    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, Any]:
        return {}


class ListedRetriever:
    """A retriever returning a fixed list of seeded references in order."""

    def __init__(self, refs: Sequence[IssueRef]) -> None:
        self.refs = tuple(refs)
        self.calls = 0

    @property
    def name(self) -> RetrieverName:
        return RetrieverName.BM25

    def readiness(self, repository: str) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.BM25,
            status=IndexStatus.READY,
            index_id="listed-index",
            issue_count=len(self.refs),
        )

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        self.calls += 1
        return RetrievalResult(
            index_id="listed-index",
            items=tuple(
                RankedIssue(issue=ref, rank=rank, retriever=RetrieverName.BM25)
                for rank, ref in enumerate(self.refs[:limit], start=1)
            ),
        )


class UnavailableRetriever:
    def __init__(
        self,
        name: RetrieverName = RetrieverName.BM25,
        status: IndexStatus = IndexStatus.MISSING,
    ) -> None:
        self._name = name
        self._status = status
        self.calls = 0

    @property
    def name(self) -> RetrieverName:
        return self._name

    def readiness(self, repository: str) -> IndexReadiness:
        return IndexReadiness(repository=repository, retriever=self._name, status=self._status)

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        self.calls += 1
        raise RetrieverUnavailableError(self.readiness(repository))


def default_provider() -> NotFetchedEvidenceProvider:
    return NotFetchedEvidenceProvider()


def query_count(engine: Engine) -> Any:
    """Context manager counting SQL statements executed on an engine."""

    from sqlalchemy import event

    class Counter:
        def __init__(self) -> None:
            self.count = 0

        def __enter__(self) -> Counter:
            event.listen(engine, "before_cursor_execute", self._before)
            return self

        def __exit__(self, *_: object) -> None:
            event.remove(engine, "before_cursor_execute", self._before)

        def _before(self, *_args: object) -> None:
            self.count += 1

    return Counter()
