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


def test_clean_document_and_query_text_golden_values() -> None:
    from issuesense.embeddings.texts import clean, creation_query_text, document_text, state_text

    assert clean("  Hello, World!  ") == "Hello, World!"
    assert clean("Running `uv sync`") == "Running `uv sync`"
    assert clean("#123 fixes UPPER_case") == "fixes UPPER_case"
    assert clean("  \n\t ") == ""
    assert document_text("  Title  ", "\n Body ") == "Title\nBody"
    assert state_text(TextState(datetime(2025, 1, 1, tzinfo=UTC), 0, "x", True)) == ""

    issue = IssueRecord(
        number=7,
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        current_title="Current",
        current_body="Current body",
        title_versions=(
            TextState(datetime(2025, 1, 1, tzinfo=UTC), 0, "Creation Title", False),
            TextState(datetime(2025, 1, 2, tzinfo=UTC), 0, "Current", False),
        ),
        body_versions=(
            TextState(datetime(2025, 1, 1, tzinfo=UTC), 0, "Creation Body", False),
            TextState(datetime(2025, 1, 2, tzinfo=UTC), 0, "Current body", False),
        ),
    )
    assert creation_query_text(issue, "title") == "Creation Title"
    assert creation_query_text(issue, "title_body") == "Creation Title\nCreation Body"
    assert state_text(None) == ""


def test_document_text_at_is_strict_before_and_state_at_inclusive_is_at_time() -> None:
    from issuesense.embeddings.texts import document_text_at, state_at_inclusive, state_text

    at = datetime(2025, 1, 1, tzinfo=UTC)
    same = datetime(2025, 1, 2, tzinfo=UTC)
    issue = IssueRecord(
        number=1,
        created_at=at,
        current_title="Current",
        current_body="Current body",
        title_versions=(
            TextState(at, 0, "Old title", False),
            TextState(same, 0, "New title", False),
        ),
        body_versions=(TextState(at, 0, "Old body", False), TextState(same, 0, "New body", False)),
    )
    assert document_text_at(issue, same) == "Old title\nOld body"
    title_state, body_state = state_at_inclusive(issue, same)
    assert state_text(title_state) == "New title"
    assert state_text(body_state) == "New body"
