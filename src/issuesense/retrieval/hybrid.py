"""RRF HybridRetriever over any two contract Retrievers."""

from __future__ import annotations

from dataclasses import dataclass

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


def _rrf_index_id(first: str, second: str, *, k: int, depth: int) -> str:
    return f"hybrid:{first}:{second}:k{k}:d{depth}"


@dataclass(frozen=True)
class HybridRetriever:
    """Reciprocal-rank fusion of two ready retrievers; default k=60, depth=100."""

    dense: Retriever
    bm25: Retriever
    k: int = 60
    depth: int = 100

    @property
    def name(self) -> RetrieverName:
        return RetrieverName.HYBRID

    def readiness(self, repository: str) -> IndexReadiness:
        readinesses: list[IndexReadiness] = []
        for retriever in (self.dense, self.bm25):
            ready = retriever.readiness(repository)
            readinesses.append(ready)
            if ready.status is not IndexStatus.READY:
                return IndexReadiness(
                    repository=repository,
                    retriever=RetrieverName.HYBRID,
                    status=ready.status,
                    index_id=ready.index_id,
                    issue_count=ready.issue_count,
                )
        dense_ready, bm25_ready = readinesses
        assert dense_ready.index_id is not None
        assert bm25_ready.index_id is not None
        return IndexReadiness(
            repository=repository,
            retriever=RetrieverName.HYBRID,
            status=IndexStatus.READY,
            index_id=_rrf_index_id(
                dense_ready.index_id, bm25_ready.index_id, k=self.k, depth=self.depth
            ),
            issue_count=min(dense_ready.issue_count or 0, bm25_ready.issue_count or 0),
        )

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        ready = self.readiness(repository)
        if ready.status is not IndexStatus.READY:
            raise RetrieverUnavailableError(ready)
        dense_result = self.dense.search(repository, query, limit=self.depth)
        bm25_result = self.bm25.search(repository, query, limit=self.depth)
        dense_items = {item.issue.number: item for item in dense_result.items}
        bm25_items = {item.issue.number: item for item in bm25_result.items}
        scores: dict[int, float] = {}
        for number, item in dense_items.items():
            # Retriever items carry their own rank; trust the returned rank.
            scores[number] = scores.get(number, 0.0) + 1.0 / (self.k + item.rank)
        for number, item in bm25_items.items():
            scores[number] = scores.get(number, 0.0) + 1.0 / (self.k + item.rank)
        ordered_numbers = sorted(scores, key=lambda number: (-scores[number], number))[:limit]
        items: list[RankedIssue] = []
        for rank, number in enumerate(ordered_numbers, start=1):
            ref: IssueRef | None = None
            if number in dense_items:
                ref = dense_items[number].issue
            if number in bm25_items:
                other = bm25_items[number].issue
                if ref is not None and ref != other:
                    raise ValueError("retrievers disagree about the issue identity")
                ref = other
            assert ref is not None
            items.append(RankedIssue(issue=ref, rank=rank, retriever=RetrieverName.HYBRID))
        assert bm25_result.index_id is not None
        assert dense_result.index_id is not None
        return RetrievalResult(
            index_id=_rrf_index_id(
                dense_result.index_id,
                bm25_result.index_id,
                k=self.k,
                depth=self.depth,
            ),
            items=tuple(items),
            query_truncated=bool(dense_result.query_truncated or bm25_result.query_truncated),
        )
