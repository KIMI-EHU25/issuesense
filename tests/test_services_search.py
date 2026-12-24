from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from issuesense.contracts import (
    EvidenceAvailability,
    IndexReadiness,
    IndexStatus,
    IssueEvidence,
    IssueRef,
    IssueSummary,
    RankedIssue,
    RepositorySummary,
    ResolutionLabel,
    RetrievalResult,
    RetrieverName,
    RetrieverUnavailableError,
    SearchRequest,
    SearchResponse,
)
from issuesense.services import DefaultSearchService
from issuesense.services.errors import MissingIssueDataError, UnknownRepositoryError
from issuesense.services.evidence import not_fetched_evidence
from tests.contract_fakes import (
    FIXTURE_REPOSITORY,
    FakeRetriever,
    fixture_response,
    fixture_summaries,
)
from tests.test_api_support import UnavailableRetriever

QUERY = "widget cache is not cleared"


class MemoryRepository:
    def __init__(self, summaries: Mapping[str, IssueSummary], slugs: Sequence[str] | None = None):
        self._summaries = dict(summaries)
        self._slugs = (
            list(slugs)
            if slugs is not None
            else sorted({summary.ref.repository for summary in self._summaries.values()})
        )

    def repositories(self) -> tuple[RepositorySummary, ...]:
        return tuple(
            RepositorySummary(
                slug=slug,
                issue_count=sum(1 for s in self._summaries.values() if s.ref.repository == slug),
            )
            for slug in self._slugs
        )

    def get_many(self, node_ids: Sequence[str]) -> Mapping[str, IssueSummary]:
        return {
            node_id: self._summaries[node_id] for node_id in node_ids if node_id in self._summaries
        }

    def get(self, repository: str, number: int) -> None:
        return None


class RecordingEvidence:
    def __init__(
        self,
        evidence: Mapping[str, IssueEvidence] | None = None,
        *,
        fail: bool = False,
    ) -> None:
        self.evidence = dict(evidence or {})
        self.fail = fail
        self.calls: list[list[str]] = []

    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, IssueEvidence]:
        self.calls.append(list(issue_node_ids))
        if self.fail:
            raise RuntimeError("synthetic evidence failure with query-like text SECRET_QUERY")
        return {
            node_id: self.evidence[node_id]
            for node_id in issue_node_ids
            if node_id in self.evidence
        }


class RankedRetriever:
    def __init__(
        self,
        name: RetrieverName,
        items: Sequence[RankedIssue],
        *,
        status: IndexStatus = IndexStatus.READY,
        query_truncated: bool = False,
    ) -> None:
        self._name = name
        self.items = tuple(items)
        self.status = status
        self.query_truncated = query_truncated
        self.search_calls = 0

    @property
    def name(self) -> RetrieverName:
        return self._name

    def readiness(self, repository: str) -> IndexReadiness:
        return IndexReadiness(
            repository=repository,
            retriever=self._name,
            status=self.status,
            index_id="ranked-index" if self.status is IndexStatus.READY else None,
        )

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        self.search_calls += 1
        if self.status is not IndexStatus.READY:
            raise RetrieverUnavailableError(self.readiness(repository))
        return RetrievalResult(
            index_id="ranked-index",
            items=self.items[:limit],
            query_truncated=self.query_truncated,
        )


def _fixture_evidence() -> dict[str, IssueEvidence]:
    return {r.issue.ref.node_id: r.evidence for r in fixture_response().results}


def test_search_returns_retriever_rank_and_batch_evidence() -> None:
    evidence = RecordingEvidence(_fixture_evidence())
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), evidence)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))

    assert isinstance(response, SearchResponse)
    assert response.repository == FIXTURE_REPOSITORY
    assert [result.rank for result in response.results] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [result.issue.title for result in response.results] == [
        result.issue.title for result in fixture_response().results
    ]
    assert response.retriever.requested is None
    assert response.retriever.used is RetrieverName.BM25
    assert response.retriever.fallback_reason is None
    assert response.retriever.index_id == "fixture-index"
    assert response.evidence_available is True
    assert response.is_fixture is True
    assert len(evidence.calls) == 1
    assert evidence.calls[0] == [result.issue.ref.node_id for result in response.results]
    assert response.timing.total_ms >= 0
    assert response.timing.retrieval_ms >= 0
    assert response.timing.evidence_ms >= 0


def test_retriever_rank_and_order_are_never_renumbered() -> None:
    summaries = fixture_summaries()
    node_ids = list(summaries)
    items = [
        RankedIssue(issue=summaries[node_ids[2]].ref, rank=17, retriever=RetrieverName.BM25),
        RankedIssue(issue=summaries[node_ids[0]].ref, rank=4, retriever=RetrieverName.BM25),
        RankedIssue(issue=summaries[node_ids[1]].ref, rank=9, retriever=RetrieverName.BM25),
    ]
    service = DefaultSearchService(
        RankedRetriever(RetrieverName.BM25, items),
        MemoryRepository(summaries),
        RecordingEvidence(_fixture_evidence()),
    )
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert [result.rank for result in response.results] == [17, 4, 9]
    assert [result.issue.ref.number for result in response.results] == [
        summaries[node_ids[2]].ref.number,
        summaries[node_ids[0]].ref.number,
        summaries[node_ids[1]].ref.number,
    ]


def test_absent_evidence_provider_marks_every_issue_not_checked() -> None:
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), None)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert response.evidence_available is False
    assert len(response.results) == 8
    for result in response.results:
        assert result.evidence.availability is EvidenceAvailability.NOT_FETCHED
        assert result.evidence.labels == (ResolutionLabel.NOT_CHECKED,)
        assert result.evidence.items == ()
        assert result.evidence.issue_node_id == result.issue.ref.node_id
        assert result.evidence.fetched_at is None


def test_failing_evidence_provider_returns_results_not_checked() -> None:
    provider = RecordingEvidence(_fixture_evidence(), fail=True)
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), provider)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert response.evidence_available is False
    assert [result.rank for result in response.results] == list(range(1, 9))
    for result in response.results:
        assert result.evidence.availability is EvidenceAvailability.NOT_FETCHED
        assert result.evidence.labels == (ResolutionLabel.NOT_CHECKED,)
    assert "SECRET_QUERY" not in response.model_dump_json()


def test_partial_evidence_mapping_marks_missing_entries_not_checked() -> None:
    evidence = _fixture_evidence()
    first = next(iter(evidence))
    provider = RecordingEvidence({first: evidence[first]})
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), provider)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert response.evidence_available is False
    assert response.results[0].evidence == evidence[first]
    for result in response.results[1:]:
        assert result.evidence.availability is EvidenceAvailability.NOT_FETCHED
        assert result.evidence.labels == (ResolutionLabel.NOT_CHECKED,)
    assert len(provider.calls) == 1


def test_evidence_provider_is_called_once_for_limit_two() -> None:
    provider = RecordingEvidence(_fixture_evidence())
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), provider)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY, limit=2))
    assert len(response.results) == 2
    assert provider.calls == [
        [
            response.results[0].issue.ref.node_id,
            response.results[1].issue.ref.node_id,
        ]
    ]


def test_named_retriever_is_used_when_ready() -> None:
    named = FakeRetriever(name=RetrieverName.DENSE)
    service = DefaultSearchService(
        FakeRetriever(),
        MemoryRepository(fixture_summaries()),
        RecordingEvidence(_fixture_evidence()),
        named_retrievers={RetrieverName.DENSE: named},
    )
    response = service.search(
        SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY, retriever=RetrieverName.DENSE)
    )
    assert response.retriever.requested is RetrieverName.DENSE
    assert response.retriever.used is RetrieverName.DENSE
    assert response.retriever.fallback_reason is None


def test_named_unavailable_retriever_is_an_error_without_fallback() -> None:
    default = FakeRetriever()
    dense = UnavailableRetriever(RetrieverName.DENSE, IndexStatus.MISSING)
    service = DefaultSearchService(
        default,
        MemoryRepository(fixture_summaries()),
        RecordingEvidence(_fixture_evidence()),
        fallback_retriever=FakeRetriever(),
        named_retrievers={RetrieverName.DENSE: dense},
    )
    with pytest.raises(RetrieverUnavailableError) as caught:
        service.search(
            SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY, retriever=RetrieverName.DENSE)
        )
    assert caught.value.readiness.status is IndexStatus.MISSING
    assert caught.value.readiness.retriever is RetrieverName.DENSE
    assert dense.calls == 0


def test_unknown_named_retriever_is_model_missing() -> None:
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), None)
    with pytest.raises(RetrieverUnavailableError) as caught:
        service.search(
            SearchRequest(
                repository=FIXTURE_REPOSITORY, query=QUERY, retriever=RetrieverName.HYBRID
            )
        )
    assert caught.value.readiness.status is IndexStatus.MODEL_MISSING
    assert caught.value.readiness.retriever is RetrieverName.HYBRID


def test_unavailable_default_falls_back_to_ready_bm25() -> None:
    default = UnavailableRetriever(RetrieverName.HYBRID, IndexStatus.MODEL_MISSING)
    fallback = FakeRetriever(name=RetrieverName.BM25)
    service = DefaultSearchService(
        default,
        MemoryRepository(fixture_summaries()),
        RecordingEvidence(_fixture_evidence()),
        fallback_retriever=fallback,
    )
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert response.retriever.requested is None
    assert response.retriever.used is RetrieverName.BM25
    assert response.retriever.fallback_reason is IndexStatus.MODEL_MISSING
    assert len(response.results) == 8


def test_explicit_bm25_request_uses_it_even_when_default_is_down() -> None:
    default = UnavailableRetriever(RetrieverName.HYBRID, IndexStatus.MODEL_MISSING)
    fallback = FakeRetriever(name=RetrieverName.BM25)
    service = DefaultSearchService(
        default,
        MemoryRepository(fixture_summaries()),
        None,
        fallback_retriever=fallback,
    )
    response = service.search(
        SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY, retriever=RetrieverName.BM25)
    )
    assert response.retriever.requested is RetrieverName.BM25
    assert response.retriever.used is RetrieverName.BM25
    assert response.retriever.fallback_reason is None


def test_default_and_fallback_unavailable_raise_default_status() -> None:
    default = UnavailableRetriever(RetrieverName.HYBRID, IndexStatus.MODEL_MISSING)
    fallback = UnavailableRetriever(RetrieverName.BM25, IndexStatus.MISSING)
    service = DefaultSearchService(
        default,
        MemoryRepository(fixture_summaries()),
        None,
        fallback_retriever=fallback,
    )
    with pytest.raises(RetrieverUnavailableError) as caught:
        service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert caught.value.readiness.status is IndexStatus.MODEL_MISSING


def test_unknown_repository_fails_before_retrieval() -> None:
    retriever = RankedRetriever(RetrieverName.BM25, ())
    service = DefaultSearchService(retriever, MemoryRepository({}), None)
    with pytest.raises(UnknownRepositoryError):
        service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert retriever.search_calls == 0


def test_retriever_item_without_issue_data_is_a_missing_data_error() -> None:
    summaries = fixture_summaries()
    missing_ref = IssueRef(node_id="I_not_in_repository", repository=FIXTURE_REPOSITORY, number=999)
    retriever = RankedRetriever(
        RetrieverName.BM25,
        (RankedIssue(issue=missing_ref, rank=1, retriever=RetrieverName.BM25),),
    )
    service = DefaultSearchService(retriever, MemoryRepository(summaries), None)
    with pytest.raises(MissingIssueDataError):
        service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))


def test_query_truncated_is_passed_through() -> None:
    summaries = fixture_summaries()
    first = next(iter(summaries.values()))
    retriever = RankedRetriever(
        RetrieverName.BM25,
        (RankedIssue(issue=first.ref, rank=1, retriever=RetrieverName.BM25),),
        query_truncated=True,
    )
    service = DefaultSearchService(retriever, MemoryRepository(summaries), None)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert response.query_truncated is True


def test_no_results_with_present_provider_keeps_evidence_available() -> None:
    provider = RecordingEvidence(_fixture_evidence())
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), provider)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query="no match"))
    assert response.results == ()
    assert response.evidence_available is True
    assert provider.calls == []


def test_provider_that_returns_only_not_fetched_evidence_is_not_available() -> None:
    provider = RecordingEvidence(
        {node_id: not_fetched_evidence(node_id) for node_id in fixture_summaries()}
    )
    service = DefaultSearchService(FakeRetriever(), MemoryRepository(fixture_summaries()), provider)
    response = service.search(SearchRequest(repository=FIXTURE_REPOSITORY, query=QUERY))
    assert len(response.results) == 8
    assert response.evidence_available is False
    for result in response.results:
        assert result.evidence.availability is EvidenceAvailability.NOT_FETCHED
        assert result.evidence.labels == (ResolutionLabel.NOT_CHECKED,)


def test_evidence_for_handles_absent_ready_and_failing_providers() -> None:
    evidence = _fixture_evidence()
    node_id = next(iter(evidence))
    summaries = fixture_summaries()
    ready = DefaultSearchService(
        FakeRetriever(), MemoryRepository(summaries), RecordingEvidence(evidence)
    )
    assert ready.evidence_for(node_id) == evidence[node_id]
    assert ready.evidence_for("I_missing") == not_fetched_evidence("I_missing")

    absent = DefaultSearchService(FakeRetriever(), MemoryRepository(summaries), None)
    assert absent.evidence_for(node_id).availability is EvidenceAvailability.NOT_FETCHED

    failing = DefaultSearchService(
        FakeRetriever(), MemoryRepository(summaries), RecordingEvidence({}, fail=True)
    )
    failed = failing.evidence_for(node_id)
    assert failed.availability is EvidenceAvailability.FAILED
    assert failed.labels == (ResolutionLabel.NOT_CHECKED,)
