"""Default search service: retrieval, issue data, then evidence in one batch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from time import perf_counter

from issuesense.contracts import (
    EvidenceAvailability,
    EvidenceProvider,
    IndexReadiness,
    IndexStatus,
    IssueEvidence,
    IssueRepository,
    Retriever,
    RetrieverName,
    RetrieverUnavailableError,
    RetrieverUse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchTiming,
)
from issuesense.services.errors import (
    MissingIssueDataError,
    UnknownRepositoryError,
)
from issuesense.services.evidence import not_fetched_evidence, unavailable_evidence

_TEST_MODULES = frozenset({"tests", "test"})
_FETCHED = frozenset({EvidenceAvailability.COMPLETE, EvidenceAvailability.INCOMPLETE})


def _marked_as_fixture(part: object) -> bool:
    """Test doubles and explicitly flagged collaborators produce invented data."""

    if bool(getattr(part, "is_fixture", False)):
        return True
    module = type(part).__module__.split(".", 1)[0]
    return module in _TEST_MODULES


class DefaultSearchService:
    """Implement :class:`issuesense.contracts.SearchService`.

    ``retriever`` is the configured default. A request may name another
    retriever; that request is answered by that retriever or fails, never by a
    silent replacement. When the unnamed default is unavailable and
    ``fallback_retriever`` (normally BM25) is ready, the fallback is used and
    the default's readiness state is reported as ``fallback_reason``.
    """

    def __init__(
        self,
        retriever: Retriever,
        repository: IssueRepository,
        evidence_provider: EvidenceProvider | None = None,
        *,
        fallback_retriever: Retriever | None = None,
        named_retrievers: Mapping[RetrieverName, Retriever] | None = None,
        is_fixture: bool = False,
    ) -> None:
        self._default = retriever
        self._repository = repository
        self._evidence_provider = evidence_provider
        self._fallback = fallback_retriever
        self._named: dict[RetrieverName, Retriever] = dict(named_retrievers or {})
        if fallback_retriever is not None:
            self._named.setdefault(fallback_retriever.name, fallback_retriever)
        self._named[retriever.name] = retriever
        parts: list[object] = [retriever, repository, evidence_provider]
        if fallback_retriever is not None:
            parts.append(fallback_retriever)
        parts.extend(self._named.values())
        self._is_fixture = is_fixture or any(
            _marked_as_fixture(part) for part in parts if part is not None
        )

    def search(self, request: SearchRequest) -> SearchResponse:
        started = perf_counter()
        if not self._repository_exists(request.repository):
            raise UnknownRepositoryError(request.repository)

        chosen, fallback_reason = self._choose(request)
        retrieved = chosen.search(
            request.repository,
            request.query,
            limit=request.limit,
        )
        retrieval_ms = (perf_counter() - started) * 1000.0

        node_ids = [item.issue.node_id for item in retrieved.items]
        summaries = self._repository.get_many(node_ids)
        for node_id in node_ids:
            if node_id not in summaries:
                raise MissingIssueDataError()

        evidence_started = perf_counter()
        evidence_by_id, evidence_available = self._collect_evidence(node_ids)
        evidence_ms = (perf_counter() - evidence_started) * 1000.0

        results = tuple(
            SearchResult(
                rank=item.rank,
                issue=summaries[item.issue.node_id],
                evidence=evidence_by_id[item.issue.node_id],
            )
            for item in retrieved.items
        )
        total_ms = (perf_counter() - started) * 1000.0
        return SearchResponse(
            repository=request.repository,
            results=results,
            retriever=RetrieverUse(
                requested=request.retriever,
                used=chosen.name,
                index_id=retrieved.index_id,
                fallback_reason=fallback_reason,
            ),
            query_truncated=retrieved.query_truncated,
            evidence_available=evidence_available,
            timing=SearchTiming(
                total_ms=max(0.0, total_ms),
                retrieval_ms=max(0.0, retrieval_ms),
                evidence_ms=max(0.0, evidence_ms),
            ),
            is_fixture=self._is_fixture,
        )

    def evidence_for(self, node_id: str) -> IssueEvidence:
        """One issue's evidence, with honest failures instead of invented data."""

        if self._evidence_provider is None:
            return not_fetched_evidence(node_id)
        try:
            got: Mapping[str, IssueEvidence] = self._evidence_provider.get_many([node_id])
        except Exception:
            return unavailable_evidence(node_id)
        evidence = got.get(node_id)
        if evidence is None or evidence.issue_node_id != node_id:
            return not_fetched_evidence(node_id)
        return evidence

    def _repository_exists(self, slug: str) -> bool:
        return any(repository.slug == slug for repository in self._repository.repositories())

    def _choose(self, request: SearchRequest) -> tuple[Retriever, IndexStatus | None]:
        if request.retriever is not None:
            chosen = self._named.get(request.retriever)
            if chosen is None:
                readiness = IndexReadiness(
                    repository=request.repository,
                    retriever=request.retriever,
                    status=IndexStatus.MODEL_MISSING,
                )
                raise RetrieverUnavailableError(readiness)
            readiness = chosen.readiness(request.repository)
            if readiness.status is not IndexStatus.READY:
                raise RetrieverUnavailableError(readiness)
            return chosen, None

        default_readiness = self._default.readiness(request.repository)
        if default_readiness.status is IndexStatus.READY:
            return self._default, None
        if self._fallback is not None and self._fallback.name is not self._default.name:
            fallback_readiness = self._fallback.readiness(request.repository)
            if fallback_readiness.status is IndexStatus.READY:
                return self._fallback, default_readiness.status
        raise RetrieverUnavailableError(default_readiness)

    def _collect_evidence(self, node_ids: Sequence[str]) -> tuple[dict[str, IssueEvidence], bool]:
        if not node_ids:
            return {}, self._evidence_provider is not None
        if self._evidence_provider is None:
            return {node_id: not_fetched_evidence(node_id) for node_id in node_ids}, False
        try:
            received: Mapping[str, IssueEvidence] = self._evidence_provider.get_many(node_ids)
        except Exception:
            return {node_id: not_fetched_evidence(node_id) for node_id in node_ids}, False

        evidence_by_id: dict[str, IssueEvidence] = {}
        complete = True
        any_fetched = False
        for node_id in node_ids:
            evidence = received.get(node_id)
            if evidence is None or evidence.issue_node_id != node_id:
                evidence_by_id[node_id] = not_fetched_evidence(node_id)
                complete = False
                continue
            evidence_by_id[node_id] = evidence
            if evidence.availability in _FETCHED:
                any_fetched = True
        return evidence_by_id, complete and any_fetched
