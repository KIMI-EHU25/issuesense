from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.config import Settings
from issuesense.evaluation.dataset import build_dataset
from issuesense.ingest import IngestService
from issuesense.models import DuplicateLink, Issue
from tests.factories import (
    T0,
    T1,
    T2,
    T4,
    make_issue,
    make_marked,
    make_target,
    make_unmarked,
)
from tests.stub_source import StubSource


def _settings() -> Settings:
    return Settings(
        database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused",
        test_database_url="postgresql+pg8000://unused:unused@127.0.0.1:55432/unused_test",
        allowed_repositories=("owner/repo",),
        incremental_overlap_seconds=300,
    )


def _issue(number: int, created, **changes):  # type: ignore[no-untyped-def]
    return make_issue(
        number=number,
        node_id=f"I_{number}",
        title=f"issue {number}",
        body=f"body {number}",
        created_at=created,
        updated_at=created,
        url=f"https://example.test/owner/repo/issues/{number}",
        **changes,
    )


def test_duplicate_graph_handles_chain_cycle_removed_other_and_missing(
    clean_db: Engine,
) -> None:
    target1 = make_target(1, node_id="I_1", created_at=T0)
    target2 = make_target(2, node_id="I_2", created_at=T1)
    target4 = make_target(4, node_id="I_4", created_at=T0)
    target5 = make_target(5, node_id="I_5", created_at=T1)
    other = make_target(1, node_id="I_other", repository="other/repo", created_at=T0)
    issues = [
        _issue(1, T0),
        _issue(2, T1, duplicate_of=target1),
        _issue(3, T2, duplicate_of=target2),
        _issue(4, T0, duplicate_of=target5),
        _issue(5, T1, duplicate_of=target4),
        _issue(
            6,
            T1,
            timeline=(
                make_marked("M6", T1, target1),
                make_unmarked("U6", T2, target1),
            ),
        ),
        _issue(7, T2, duplicate_of=other),
        _issue(8, T2, timeline=(make_marked("M8", T1, None),)),
    ]
    source = StubSource(issues)
    result = IngestService(clean_db, source, _settings(), page_size=100, now=lambda: T4).ingest(
        "owner/repo", full=True
    )
    assert result.status == "completed"
    assert result.inserted == 8

    with Session(clean_db) as session, session.begin():
        issue6 = session.scalar(select(Issue).where(Issue.number == 6))
        assert issue6 is not None
        session.add(
            DuplicateLink(
                duplicate_issue_id=issue6.id,
                record_key="manual_missing_current",
                canonical_node_id=None,
                canonical_number=None,
                canonical_repository=None,
                canonical_created_at=None,
                target_kind="missing",
                target_typename=None,
                source="issue_duplicate_of",
                evidence_event_id=None,
                marked_at=None,
                removed_at=None,
                removed_event_id=None,
                is_current=True,
                marker_role="unknown",
            )
        )

    dataset = build_dataset(clean_db, extracted_at=T4)
    assert len(dataset.repositories) == 1
    queries = {query.number: query for query in dataset.queries}
    assert set(queries) == {2, 3, 5}
    assert queries[3].earlier_cluster_members == (1, 2)
    assert queries[3].direct_target == 2
    assert queries[3].direct_target_earlier is True
    assert queries[5].earlier_cluster_members == (4,)
    assert queries[5].direct_target == 4
    assert 4 not in queries
    assert 6 not in queries
    assert 7 not in queries
    assert 8 not in queries

    accounting = dataset.repositories["owner/repo"].link_accounting
    assert accounting["used_edges"] == 4
    assert accounting["current_other_repository"] == 1
    assert accounting["current_target_missing"] == 1
    assert accounting["not_current"] >= 2
