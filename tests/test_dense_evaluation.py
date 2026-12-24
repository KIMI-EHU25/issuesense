from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from issuesense.embeddings.index import DenseIndex
from issuesense.embeddings.texts import all_r2b_texts, document_text, text_digest
from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus, TextState
from issuesense.evaluation.dataset import (
    DatasetQuery,
    DatasetRepository,
    EvaluationDataset,
)
from issuesense.evaluation.r2b import candidate_dense_documents, dense_outcomes

REPO = "org/repo"
T0 = datetime(2025, 1, 1, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
T2 = T0 + timedelta(hours=2)
T3 = T0 + timedelta(hours=3)
T4 = T0 + timedelta(hours=4)


def _state(at: datetime, text: str | None, sequence: int = 0) -> TextState:
    return TextState(at, sequence, text, False)


def _issue(
    number: int,
    created: datetime,
    *,
    title_versions: tuple[TextState, ...],
    body_versions: tuple[TextState, ...],
    current_title: str,
    current_body: str | None,
) -> IssueRecord:
    return IssueRecord(
        number=number,
        created_at=created,
        current_title=current_title,
        current_body=current_body,
        title_versions=title_versions,
        body_versions=body_versions,
    )


def _fixture() -> tuple[RepositoryCorpus, EvaluationDataset]:
    issues = (
        _issue(
            1,
            T0,
            title_versions=(_state(T0, "alpha"), _state(T4, "alpha later")),
            body_versions=(_state(T0, "one"), _state(T4, "one later")),
            current_title="alpha later",
            current_body="one later",
        ),
        _issue(
            2,
            T1,
            title_versions=(_state(T1, "beta"), _state(T2, "zeta")),
            body_versions=(_state(T1, "two"),),
            current_title="zeta",
            current_body="two",
        ),
        _issue(
            3,
            T2,
            title_versions=(_state(T2, "gamma"),),
            body_versions=(_state(T2, "three"),),
            current_title="gamma",
            current_body="three",
        ),
        _issue(
            4,
            T1,
            title_versions=(_state(T1, ""),),
            body_versions=(_state(T1, ""),),
            current_title="",
            current_body="",
        ),
        _issue(
            5,
            T0,
            title_versions=(_state(T0, "beta"),),
            body_versions=(_state(T0, "two"),),
            current_title="beta",
            current_body="two",
        ),
    )
    query = DatasetQuery(
        repository=REPO,
        number=3,
        cluster_id=1,
        earlier_cluster_members=(1, 2),
        direct_target=1,
        direct_target_earlier=True,
        eligible_forms=("title", "title_body"),
    )
    empty_query = DatasetQuery(
        repository=REPO,
        number=4,
        cluster_id=1,
        earlier_cluster_members=(1,),
        direct_target=1,
        direct_target_earlier=True,
        eligible_forms=("title",),
    )
    dataset = EvaluationDataset(
        name="tiny",
        extracted_at="2025-01-01T05:00:00+00:00",
        fingerprint_version="x",
        repositories={
            REPO: DatasetRepository(
                slug=REPO,
                fingerprint="a" * 64,
                extracted_at="2025-01-01T05:00:00+00:00",
                issue_count=5,
                version_count=7,
                link_count=0,
                link_accounting={},
                query_count=1,
            )
        },
        queries=(query, empty_query),
        excluded_sources=(),
    )
    return RepositoryCorpus(REPO, issues), dataset


def _unit(x: float, y: float) -> np.ndarray:
    vector = np.asarray([x, y], dtype=np.float32)
    return vector / np.linalg.norm(vector)


def _index(dataset: EvaluationDataset, corpus: RepositoryCorpus) -> DenseIndex:
    texts = all_r2b_texts(dataset, {REPO: corpus})
    vectors = {
        "gamma": _unit(1.0, 0.0),
        "gamma\nthree": _unit(1.0, 0.0),
        "beta\ntwo": _unit(0.9, 0.1),
        "alpha\none": _unit(0.2, 1.0),
        "zeta\ntwo": _unit(0.1, 0.9),
        "alpha later\none later": _unit(0.5, 0.8),
    }
    rows = [vectors.get(text, _unit(0.0, 1.0)) for text in texts.values()]
    return DenseIndex(
        config={"dimensions": 2},
        index_key="i" * 64,
        text_digests=tuple(texts),
        vectors=np.stack(rows).astype(np.float32),
    )


def test_dense_candidate_time_state_uses_strict_replay_and_current_snapshot() -> None:
    corpus, dataset = _fixture()
    documents = candidate_dense_documents({REPO: corpus}, dataset)
    replay = documents[(REPO, 3, "replay")]
    snapshot = documents[(REPO, 3, "snapshot")]
    assert replay.numbers.tolist() == [1, 2, 4, 5]
    assert replay.digests[0] == text_digest(document_text("alpha", "one"))
    assert replay.digests[1] == text_digest(document_text("beta", "two"))
    assert replay.digests[2] is None  # empty text has no vector
    assert snapshot.digests[0] == text_digest(document_text("alpha later", "one later"))
    assert snapshot.digests[1] == text_digest(document_text("zeta", "two"))


def test_dense_ranking_direction_ties_multiple_answers_and_direct_rank() -> None:
    corpus, dataset = _fixture()
    index = _index(dataset, corpus)
    outcomes, tops = dense_outcomes({REPO: corpus}, dataset, {0: index})
    replay = outcomes[(0, "replay", "title", REPO)][0]
    snapshot = outcomes[(0, "snapshot", "title", REPO)][0]
    # Replay sees the pre-T2 text of issue 2 ("beta") and not the T2 rename.
    # Issue 5 has equal text; equal scores tie to the lower number 2.
    assert replay.top10 == (2, 5, 1)
    assert replay.first_correct_rank == 1  # issue 2 is also a correct answer
    assert replay.direct_target_rank == 3
    # Current snapshot sees "zeta" for issue 2 and current issue 1.
    assert snapshot.top10 == (5, 1, 2)
    assert snapshot.first_correct_rank == 2
    assert snapshot.direct_target_rank == 2
    assert tops[(0, "replay", "title", REPO, 3)][:3] == (2, 5, 1)
    # An empty document is skipped while all five issue identities exist.
    assert 4 not in replay.top10
    assert 4 not in snapshot.top10


def test_empty_query_returns_no_results_and_counts_as_a_miss() -> None:
    corpus, dataset = _fixture()
    index = _index(dataset, corpus)
    outcomes, _tops = dense_outcomes({REPO: corpus}, dataset, {0: index})
    empty = outcomes[(0, "replay", "title", REPO)][1]
    assert empty.top10 == ()
    assert empty.first_correct_rank is None
    assert empty.direct_target_rank is None


def test_dense_rounds_scores_to_six_decimals_before_ranking() -> None:
    corpus, dataset = _fixture()
    index = _index(dataset, corpus)
    # All three candidate scores are 0.123456 after rounding.  On exact raw
    # scores issue 2 (and the equal-text issue 5) beat issue 1; on the rounded
    # tie lower issue number 1 must come first.
    query_row = index.row_for_text("gamma")
    assert query_row is not None
    index.vectors[query_row] = np.asarray([1.0, 0.0], dtype=np.float32)
    for text, score in (
        ("alpha\none", 0.1234561),
        ("beta\ntwo", 0.1234564),
    ):
        row = index.row_for_text(text)
        assert row is not None
        index.vectors[row] = np.asarray([score, np.sqrt(1.0 - score * score)], dtype=np.float32)
    outcomes, _tops = dense_outcomes({REPO: corpus}, dataset, {0: index})
    replay = outcomes[(0, "replay", "title", REPO)][0]
    assert replay.top10 == (1, 2, 5)


def test_dense_refuses_a_required_text_without_a_vector() -> None:
    corpus, dataset = _fixture()
    index = _index(dataset, corpus)
    missing = text_digest(document_text("alpha", "one"))
    keep = [i for i, digest in enumerate(index.text_digests) if digest != missing]
    incomplete = DenseIndex(
        config=index.config,
        index_key=index.index_key,
        text_digests=tuple(index.text_digests[i] for i in keep),
        vectors=index.vectors[keep],
    )
    with pytest.raises(KeyError, match="required dense text"):
        dense_outcomes({REPO: corpus}, dataset, {0: incomplete})
