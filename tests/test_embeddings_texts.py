from datetime import UTC, datetime

from issuesense.embeddings.texts import (
    all_document_texts,
    document_state_texts,
    snapshot_document_text,
)
from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus, TextState


def test_snapshot_only_current_text_is_added_even_without_a_historical_state() -> None:
    at = datetime(2025, 1, 1, tzinfo=UTC)
    issue = IssueRecord(
        number=1,
        created_at=at,
        current_title="Current title not in history",
        current_body="Current body not in history",
        title_versions=(TextState(at, 0, "Old title", False),),
        body_versions=(TextState(at, 0, "Old body", False),),
    )
    corpus = RepositoryCorpus("org/repo", (issue,))
    historical = set(document_state_texts(corpus))
    assert "Old title\nOld body" in historical
    assert "Current title not in history\nCurrent body not in history" not in historical
    snapshot = snapshot_document_text(issue)
    assert snapshot in all_document_texts([corpus])
    assert "Old title\nOld body" in all_document_texts([corpus])
