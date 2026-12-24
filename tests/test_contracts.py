from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import insert, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from issuesense.contracts import (
    LABEL_TEXT,
    MAX_QUERY_CHARACTERS,
    EvidenceAvailability,
    EvidenceCategory,
    EvidenceItem,
    EvidenceProvider,
    IndexStatus,
    ResolutionLabel,
    Retriever,
    RetrieverUnavailableError,
    SearchRequest,
    contract_schema,
)
from issuesense.models import EmbeddingIndex, Issue, IssueEmbedding, Repository
from tests.contract_fakes import (
    FIXTURE_REPOSITORY,
    FakeEvidenceProvider,
    FakeRetriever,
    fixture_response,
)
from tests.factories import T0

SCHEMA = Path(__file__).resolve().parents[1] / "docs" / "contracts" / "v1.schema.json"


def test_published_schema_matches_the_code() -> None:
    assert json.loads(SCHEMA.read_text(encoding="utf-8")) == contract_schema(), (
        "The contract changed. Contract v1 is frozen; ask the Engineering Manager."
    )


def test_fixture_is_marked_and_covers_the_important_states() -> None:
    response = fixture_response()
    assert response.is_fixture is True
    labels = {label for result in response.results for label in result.evidence.labels}
    assert {
        ResolutionLabel.CLOSED_BY_MERGED_PR,
        ResolutionLabel.DOCUMENTED_WORKAROUND,
        ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX,
        ResolutionLabel.NOT_CHECKED,
        ResolutionLabel.REOPENED,
    } <= labels
    assert {result.evidence.availability for result in response.results} == {
        EvidenceAvailability.COMPLETE,
        EvidenceAvailability.INCOMPLETE,
        EvidenceAvailability.NOT_FETCHED,
    }


def test_every_label_has_text_and_none_claims_a_fix() -> None:
    assert set(LABEL_TEXT) == set(ResolutionLabel)
    for label, shown in LABEL_TEXT.items():
        if label is not ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX:
            assert "fix" not in shown.lower()


def test_evidence_item_needs_exactly_its_own_detail() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(category=EvidenceCategory.COMMENT, source_url="https://example.test/1")
    item = fixture_response().results[0].evidence.items[0]
    with pytest.raises(ValidationError):
        EvidenceItem(
            category=EvidenceCategory.COMMENT,
            source_url="https://example.test/1",
            pull_request=item.pull_request,
        )


def test_search_request_limits() -> None:
    SearchRequest(repository="a/b", query="x" * MAX_QUERY_CHARACTERS)
    for bad in (
        {"repository": "a/b", "query": ""},
        {"repository": "a/b", "query": "x" * (MAX_QUERY_CHARACTERS + 1)},
        {"repository": "not a slug", "query": "x"},
        {"repository": "a/b", "query": "x", "limit": 0},
        {"repository": "a/b", "query": "x", "limit": 51},
        {"repository": "a/b", "query": "x", "unknown": 1},
    ):
        with pytest.raises(ValidationError):
            SearchRequest.model_validate(bad)


def test_fakes_follow_the_interfaces() -> None:
    retriever: Retriever = FakeRetriever()
    evidence: EvidenceProvider = FakeEvidenceProvider()
    found = retriever.search(FIXTURE_REPOSITORY, "anything", limit=3)
    assert [item.rank for item in found.items] == [1, 2, 3]
    entries = evidence.get_many([found.items[0].issue.node_id, "I_unknown"])
    assert entries["I_unknown"].availability is EvidenceAvailability.NOT_FETCHED
    missing: Retriever = FakeRetriever(status=IndexStatus.MISSING)
    with pytest.raises(RetrieverUnavailableError) as caught:
        missing.search(FIXTURE_REPOSITORY, "private words", limit=3)
    assert "private words" not in str(caught.value)


def test_vectors_are_stored_and_searched_exactly(clean_db: Engine) -> None:
    with clean_db.begin() as connection:
        repository_id = connection.execute(
            insert(Repository).values(node_id="R", owner="o", name="r").returning(Repository.id)
        ).scalar_one()
        issue_ids = [
            connection.execute(
                insert(Issue)
                .values(
                    repository_id=repository_id,
                    node_id=f"I{number}",
                    number=number,
                    title="t",
                    state="OPEN",
                    created_at=T0,
                    updated_at=T0,
                    url="u",
                    title_recovery="unchanged",
                    body_recovery="unchanged",
                    content_digest="0" * 64,
                    last_seen_at=T0,
                )
                .returning(Issue.id)
            ).scalar_one()
            for number in (1, 2)
        ]
        index_id = connection.execute(
            insert(EmbeddingIndex)
            .values(
                repository_id=repository_id,
                index_key="k" * 64,
                config={},
                dimensions=2,
                content_fingerprint="f" * 64,
                issue_count=2,
            )
            .returning(EmbeddingIndex.id)
        ).scalar_one()
        rows = [
            {
                "embedding_index_id": index_id,
                "issue_id": issue_id,
                "text_digest": "d" * 64,
                "embedding": vector,
            }
            for issue_id, vector in zip(issue_ids, ([1.0, 0.0], [0.6, 0.8]), strict=True)
        ]
        connection.execute(insert(IssueEmbedding), rows)
        stored = connection.scalars(
            select(IssueEmbedding.embedding).order_by(IssueEmbedding.issue_id)
        ).all()
        assert stored == [(1.0, 0.0), pytest.approx((0.6, 0.8))]
        distance = "SELECT issue_id FROM issue_embedding ORDER BY embedding <=> CAST(:q AS vector)"
        nearest: Sequence[int] = connection.execute(text(distance), {"q": "[0,1]"}).scalars().all()
        assert nearest == [issue_ids[1], issue_ids[0]]
    with pytest.raises(IntegrityError), clean_db.begin() as connection:
        connection.execute(insert(IssueEmbedding), rows[:1])
