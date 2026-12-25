from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.contracts import (
    AuthorRole,
    CommentKind,
    EvidenceAvailability,
    EvidenceCategory,
    IssueEvidence,
    PullRequestRelation,
    PullRequestState,
    ResolutionLabel,
)
from issuesense.evidence import provider as evidence_provider
from issuesense.evidence import rules
from issuesense.evidence.provider import DEFAULT_AUDITED_REPOSITORIES, StoredEvidenceProvider
from issuesense.models import IssuePullRequestLink, PullRequest
from tests.factories import T0, T1, T2, T3, T4
from tests.test_evidence_support import (
    node_for,
    reset_evidence_tables,
    seed_changed_file,
    seed_comment,
    seed_duplicate,
    seed_issue,
    seed_link,
    seed_pull_request,
    seed_repository,
    seed_state,
)


@pytest.fixture
def evidence_db(clean_db: Engine) -> Engine:
    reset_evidence_tables(clean_db)
    return clean_db


@pytest.fixture(autouse=True)
def _pre_switch_comment_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the pre-Beta classification tests focused on rules, not the switch."""

    monkeypatch.setattr(rules, "DISABLED_COMMENT_KINDS", frozenset())


def _provider(engine: Engine) -> StoredEvidenceProvider:
    return StoredEvidenceProvider(engine)


def _evidence(engine: Engine, number: int) -> IssueEvidence:
    node_id = node_for(number)
    return _provider(engine).get_many([node_id])[node_id]


def _labels(evidence: IssueEvidence) -> set[ResolutionLabel]:
    return set(evidence.labels)


def test_open_issue_with_workaround(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="As a workaround, run `uv pip install pkg==1.0.0`.",
        author_association="NONE",
    )
    evidence = _evidence(evidence_db, 1)
    assert evidence.availability is EvidenceAvailability.COMPLETE
    assert set(evidence.labels) == {ResolutionLabel.DOCUMENTED_WORKAROUND}
    assert evidence.items_total == 1
    assert evidence.items[0].comment is not None
    assert evidence.items[0].comment.kind is CommentKind.WORKAROUND
    assert evidence.items[0].comment.author_role is AuthorRole.OTHER
    assert evidence.items[0].source_url.startswith("https://github.com/")


def test_closed_completed_without_a_fix(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    evidence = _evidence(evidence_db, 1)
    assert set(evidence.labels) == {ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX}
    assert evidence.items == ()
    assert evidence.items_total == 0


def test_linked_pull_request_never_merged(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(
        evidence_db, "PR_closed", state="CLOSED", merged_at=None, closed_at=T2
    )
    seed_link(evidence_db, issue_id, pull_request_id)
    evidence = _evidence(evidence_db, 1)
    assert set(evidence.labels) == {ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX}
    assert evidence.items_total == 1
    item = evidence.items[0]
    assert item.pull_request is not None
    assert item.pull_request.state is PullRequestState.CLOSED
    assert item.pull_request.relation is PullRequestRelation.CLOSING


def test_pull_request_in_another_repository(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(
        evidence_db,
        "PR_other",
        repository="elsewhere/project",
        number=7,
    )
    seed_link(evidence_db, issue_id, pull_request_id)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        source="closed_event",
        source_key="CE_other_repo",
        linked_at=T2,
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR in evidence.labels
    assert evidence.items[0].pull_request is not None
    assert evidence.items[0].pull_request.same_repository is False
    assert evidence.items[0].pull_request.repository == "elsewhere/project"


def test_other_repository_merged_mention_gives_no_label_and_no_item(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    pull_request_id = seed_pull_request(
        evidence_db,
        "PR_other_mention",
        repository="elsewhere/project",
        number=8,
    )
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        relation="mentioned",
        source="cross_reference",
        source_key="XREF_other",
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.RELATED_MERGED_PR not in evidence.labels
    assert evidence.items_total == 0
    assert evidence.items == ()

    with Session(evidence_db) as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(PullRequest)
                .where(PullRequest.node_id == "PR_other_mention")
            )
            == 1
        )
        assert (
            session.scalar(
                select(func.count())
                .select_from(IssuePullRequestLink)
                .where(IssuePullRequestLink.issue_id == issue_id)
            )
            == 1
        )


def test_same_repository_merged_mention_keeps_label_and_item(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    pull_request_id = seed_pull_request(
        evidence_db,
        "PR_same_mention",
        number=9,
        state="MERGED",
    )
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        relation="mentioned",
        source="cross_reference",
        source_key="XREF_same",
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.RELATED_MERGED_PR in evidence.labels
    assert evidence.items_total == 1
    assert evidence.items[0].pull_request is not None


def test_commit_as_closer(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(evidence_db, "PR_commit")
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        source="closed_event_commit",
        source_key="CE_commit",
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR in evidence.labels
    assert evidence.items[0].pull_request is not None
    assert evidence.items[0].pull_request.relation is PullRequestRelation.CLOSING


def test_reopened_after_the_merge(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="OPEN",
        state_reason="REOPENED",
    )
    seed_state(
        evidence_db,
        issue_id,
        last_closed_at=T2,
        last_reopened_at=T3,
    )
    pull_request_id = seed_pull_request(evidence_db, "PR_merged")
    seed_link(evidence_db, issue_id, pull_request_id)
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.FIX_REPORTED_BY_TEAM not in evidence.labels
    assert set(evidence.labels) == {
        ResolutionLabel.RELATED_MERGED_PR,
        ResolutionLabel.REOPENED,
    }
    assert evidence.items_total == 1
    assert evidence.items[0].pull_request is not None
    assert evidence.items[0].pull_request.state is PullRequestState.MERGED


def test_reopened_after_merge_then_closed_again_is_not_closed_by_merged_pr(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(
        evidence_db,
        issue_id,
        last_closed_at=T4,
        last_reopened_at=T3,
    )
    pull_request_id = seed_pull_request(evidence_db, "PR_stale", merged_at=T2)
    seed_link(evidence_db, issue_id, pull_request_id)
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.FIX_REPORTED_BY_TEAM not in evidence.labels
    assert set(evidence.labels) == {
        ResolutionLabel.RELATED_MERGED_PR,
        ResolutionLabel.REOPENED,
        ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX,
    }


def test_old_closed_event_is_not_the_last_closing_event(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T4)
    pull_request_id = seed_pull_request(evidence_db, "PR_old_event", merged_at=T2)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        source="closed_event",
        source_key="CE_old",
        linked_at=T2,
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.RELATED_MERGED_PR in evidence.labels


def test_reopened_guard_blocks_a_named_last_event(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(
        evidence_db,
        issue_id,
        last_closed_at=T2,
        last_reopened_at=T2,
    )
    pull_request_id = seed_pull_request(evidence_db, "PR_reopened_guard", merged_at=T2)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        source="closed_event",
        source_key="CE_reopened_guard",
        linked_at=T2,
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.RELATED_MERGED_PR in evidence.labels


def test_closing_reference_and_comment_name_the_same_pull_request(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(evidence_db, "PR_same", number=30)
    seed_link(evidence_db, issue_id, pull_request_id)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        source="closed_event",
        source_key="CE_same",
        linked_at=T2,
    )
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        relation="mentioned",
        source="comment_text",
        source_key="C_fix",
        linked_at=T1,
    )
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_fix",
        body="Should be resolved by #30 let us know if not!",
        created_at=T1,
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR in evidence.labels
    assert ResolutionLabel.FIX_REPORTED_BY_TEAM in evidence.labels
    assert evidence.items_total == 2
    pull_requests = [item for item in evidence.items if item.pull_request is not None]
    comments = [item for item in evidence.items if item.comment is not None]
    assert len(pull_requests) == 1
    assert len(comments) == 1
    assert comments[0].comment is not None
    assert comments[0].comment.kind is CommentKind.FIX_REFERENCE
    assert comments[0].comment.referenced_pull_requests == ("PR_same",)


def test_question_about_a_workaround(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="Is there any workaround for this?",
    )
    evidence = _evidence(evidence_db, 1)
    assert set(evidence.labels) == {ResolutionLabel.OPEN_WITHOUT_EVIDENCE}
    assert evidence.items_total == 1
    assert evidence.items[0].comment is not None
    assert evidence.items[0].comment.kind is CommentKind.UNCLASSIFIED


def test_quoted_text_is_ignored(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="> As a workaround, try the old release.\n\nThanks for the report.",
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.DOCUMENTED_WORKAROUND not in evidence.labels
    assert set(evidence.labels) == {ResolutionLabel.OPEN_WITHOUT_EVIDENCE}


def test_bot_and_minimized_comments_are_ignored(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_bot",
        body="As a workaround, do the bot thing.",
        author_kind="bot",
    )
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_min",
        body="As a workaround, do the minimized thing.",
        is_minimized=True,
        minimized_reason="outdated",
    )
    evidence = _evidence(evidence_db, 1)
    assert set(evidence.labels) == {ResolutionLabel.OPEN_WITHOUT_EVIDENCE}
    assert evidence.items == ()


def test_deleted_author_is_unknown_not_team(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="As a workaround, run `uv pip install pkg==1.0.0`.",
        author_association="NONE",
        author_kind="deleted",
    )
    evidence = _evidence(evidence_db, 1)
    assert set(evidence.labels) == {ResolutionLabel.DOCUMENTED_WORKAROUND}
    assert evidence.items[0].comment is not None
    assert evidence.items[0].comment.author_role is AuthorRole.UNKNOWN


def test_not_planned_with_and_without_a_reason(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    with_reason = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="NOT_PLANNED",
    )
    seed_state(evidence_db, with_reason)
    seed_comment(
        evidence_db,
        with_reason,
        body="We won't add this because it is out of scope.",
    )
    without_reason = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=2,
        state="CLOSED",
        state_reason="NOT_PLANNED",
    )
    seed_state(evidence_db, without_reason)
    first = _evidence(evidence_db, 1)
    second = _evidence(evidence_db, 2)
    assert set(first.labels) == {ResolutionLabel.DECLINED}
    assert set(second.labels) == {ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX}


def test_duplicate(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="DUPLICATE",
    )
    seed_state(evidence_db, issue_id)
    seed_duplicate(evidence_db, issue_id, target_number=999)
    evidence = _evidence(evidence_db, 1)
    assert set(evidence.labels) == {ResolutionLabel.DUPLICATE}
    duplicate_items = [
        item for item in evidence.items if item.category is EvidenceCategory.DUPLICATE
    ]
    assert len(duplicate_items) == 1
    assert duplicate_items[0].duplicate is not None
    assert duplicate_items[0].duplicate.number == 999
    assert duplicate_items[0].duplicate.repository == "astral-sh/uv"


def test_more_than_eight_items_is_truncated(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    for index in range(10):
        pull_request_id = seed_pull_request(
            evidence_db,
            f"PR_many_{index}",
            number=10 + index,
            state="OPEN",
        )
        seed_link(
            evidence_db,
            issue_id,
            pull_request_id,
            relation="mentioned",
            source="cross_reference",
            source_key=f"XREF_{index}",
            linked_at=T0,
        )
    evidence = _evidence(evidence_db, 1)
    assert evidence.items_total == 10
    assert len(evidence.items) == 8
    assert evidence.truncated is True
    assert all(item.source_url.startswith("https://github.com/") for item in evidence.items)


def test_user_fix_suggestion_does_not_become_team_statement(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    pull_request_id = seed_pull_request(evidence_db, "PR_suggested", number=30)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        relation="mentioned",
        source="comment_text",
        source_key="C_user",
    )
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_user",
        body="I think this should be fixed by #30.",
        author_association="NONE",
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.FIX_REPORTED_BY_TEAM not in evidence.labels
    assert not any(
        item.comment is not None and item.comment.kind is CommentKind.FIX_REFERENCE
        for item in evidence.items
    )


def test_later_contradiction_survives_and_removes_fix_labels(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(evidence_db, "PR_fix", number=30, merged_at=T2)
    seed_link(evidence_db, issue_id, pull_request_id)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        relation="mentioned",
        source="comment_text",
        source_key="C_fix",
        linked_at=T1,
    )
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_fix",
        body="Should be resolved by #30 let us know if not!",
        created_at=T1,
    )
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_contra",
        body="This still happens after the merge.",
        created_at=T3,
        url="https://github.com/astral-sh/uv/issues/1#issuecomment-contra",
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.FIX_REPORTED_BY_TEAM not in evidence.labels
    assert ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX in evidence.labels
    kinds = [item.comment.kind for item in evidence.items if item.comment is not None]
    assert CommentKind.FIX_REFERENCE in kinds
    assert CommentKind.UNCLASSIFIED in kinds
    urls = {item.source_url for item in evidence.items}
    assert "https://github.com/astral-sh/uv/issues/1#issuecomment-contra" in urls


def test_hostile_control_characters_reach_an_excerpt_cleanly(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="As a workaround, run `uv pip install pkg==1.0.0`\x01\x1b[31m\u200b.",
    )
    evidence = _evidence(evidence_db, 1)
    comment = evidence.items[0].comment
    assert comment is not None
    excerpt = comment.excerpt
    assert "\x1b" not in excerpt
    assert "\u200b" not in excerpt
    assert len(excerpt) <= 400


def test_failed_incomplete_and_not_fetched_have_distinct_availability(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    failed = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="OPEN",
    )
    seed_state(
        evidence_db,
        failed,
        status="failed",
        error_type="graphql_error",
        fetched_at=T4,
    )
    incomplete = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=2,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, incomplete, status="incomplete", error_type="schema_error")
    provider = _provider(evidence_db)
    result = provider.get_many([node_for(1), node_for(2), node_for(3), "I_unknown"])
    assert result[node_for(1)].availability is EvidenceAvailability.FAILED
    assert result[node_for(1)].labels == (ResolutionLabel.NOT_CHECKED,)
    assert result[node_for(1)].items == ()
    assert result[node_for(2)].availability is EvidenceAvailability.INCOMPLETE
    assert ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX in result[node_for(2)].labels
    assert result[node_for(3)].availability is EvidenceAvailability.NOT_FETCHED
    assert result[node_for(3)].labels == (ResolutionLabel.NOT_CHECKED,)
    assert result["I_unknown"].availability is EvidenceAvailability.NOT_FETCHED


def test_query_count_is_constant_for_ten_and_fifty_issues(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    for number in range(1, 51):
        issue_id = seed_issue(evidence_db, repository_id=repository_id, number=number)
        seed_state(evidence_db, issue_id)
        seed_comment(
            evidence_db,
            issue_id,
            node_id=f"C_{number}",
            body="This happens because of the resolver.",
        )
    provider = _provider(evidence_db)
    ten = [node_for(number) for number in range(1, 11)]
    fifty = [node_for(number) for number in range(1, 51)]

    def count_queries(node_ids: list[str]) -> int:
        count = 0

        def before_execute(*args: object) -> None:
            nonlocal count
            count += 1

        event.listen(evidence_db, "before_cursor_execute", before_execute)
        try:
            result = provider.get_many(node_ids)
            assert len(result) == len(node_ids)
        finally:
            event.remove(evidence_db, "before_cursor_execute", before_execute)
        return count

    assert count_queries(ten) == count_queries(fifty)


def test_all_items_have_github_source_urls(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(evidence_db, "PR_url")
    seed_link(evidence_db, issue_id, pull_request_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="As a workaround, run `uv pip install pkg==1.0.0`.",
        author_association="NONE",
    )
    evidence = _evidence(evidence_db, 1)
    assert evidence.items
    for item in evidence.items:
        assert item.source_url.startswith("https://github.com/")
        assert isinstance(item.category, EvidenceCategory)
    assert evidence.fetched_at == T4
    assert evidence.rules_version == "1.2"


def test_changed_files_stored_for_closing_pr(evidence_db: Engine) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id)
    pull_request_id = seed_pull_request(
        evidence_db,
        "PR_files",
        changed_file_count=2,
        files_complete=True,
    )
    seed_link(evidence_db, issue_id, pull_request_id)
    seed_changed_file(evidence_db, pull_request_id, path="a.py")
    seed_changed_file(evidence_db, pull_request_id, path="b.py")
    evidence = _evidence(evidence_db, 1)
    pull_request = evidence.items[0].pull_request
    assert pull_request is not None
    assert pull_request.changed_files_total == 2
    assert [file.path for file in pull_request.changed_files] == ["a.py", "b.py"]


def test_open_issue_with_merged_closing_pr_is_not_closed_by_merged_pr(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1, state="OPEN")
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(evidence_db, "PR_open_merged", number=30)
    seed_link(evidence_db, issue_id, pull_request_id)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        source="closed_event",
        source_key="CE_open_reopened",
        linked_at=T2,
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.RELATED_MERGED_PR in evidence.labels


def test_closing_pr_closed_without_merge_gives_neither_closed_by_nor_related(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
        closed_at=T2,
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(
        evidence_db, "PR_closed_unmerged", number=30, state="CLOSED", merged_at=None
    )
    seed_link(evidence_db, issue_id, pull_request_id)
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.RELATED_MERGED_PR not in evidence.labels


def test_closed_duplicate_long_before_merge_is_related_not_closed_by(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="DUPLICATE",
        closed_at=T1,
    )
    seed_state(evidence_db, issue_id, last_closed_at=T1)
    pull_request_id = seed_pull_request(evidence_db, "PR_late", number=30, merged_at=T4)
    seed_link(evidence_db, issue_id, pull_request_id)
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.RELATED_MERGED_PR in evidence.labels


def test_completed_close_more_than_one_day_before_merge_is_related(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
        closed_at=T1,
    )
    seed_state(evidence_db, issue_id, last_closed_at=T1)
    pull_request_id = seed_pull_request(evidence_db, "PR_late_completed", number=30, merged_at=T4)
    seed_link(evidence_db, issue_id, pull_request_id)
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.RELATED_MERGED_PR in evidence.labels


def test_completed_close_within_one_day_of_merge_without_naming_event_is_related(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
        closed_at=T3,
    )
    seed_state(evidence_db, issue_id, last_closed_at=T3)
    pull_request_id = seed_pull_request(evidence_db, "PR_same_day", number=30, merged_at=T4)
    seed_link(evidence_db, issue_id, pull_request_id)
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.RELATED_MERGED_PR in evidence.labels


def test_last_closing_event_naming_pr_or_commit_is_closed_by(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    for index, source in enumerate(("closed_event", "closed_event_commit")):
        number = 10 + index
        issue_id = seed_issue(
            evidence_db,
            repository_id=repository_id,
            number=number,
            state="CLOSED",
            state_reason=None,
            closed_at=T0,
        )
        seed_state(evidence_db, issue_id, last_closed_at=T0)
        pull_request_id = seed_pull_request(
            evidence_db, f"PR_event_{index}", number=40 + index, merged_at=T4
        )
        seed_link(
            evidence_db,
            issue_id,
            pull_request_id,
            source=source,
            source_key=f"event-{index}",
            linked_at=T0,
        )
        evidence = _evidence(evidence_db, number)
        assert ResolutionLabel.CLOSED_BY_MERGED_PR in evidence.labels


def test_beta_switch_off_shows_disabled_workaround_as_unclassified_link(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rules, "DISABLED_COMMENT_KINDS", frozenset({CommentKind.WORKAROUND}))
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="As a workaround, use `--no-project`.",
        author_association="NONE",
    )
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.DOCUMENTED_WORKAROUND not in evidence.labels
    assert any(
        item.comment is not None and item.comment.kind is CommentKind.UNCLASSIFIED
        for item in evidence.items
    )


def test_unaudited_repository_is_not_checked_even_when_data_is_stored(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db, "example/widgets")
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        node_id="I_widgets_1",
    )
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        body="This is intended because the cache is shared.",
        author_association="MEMBER",
    )
    provider = StoredEvidenceProvider(evidence_db)
    evidence = provider.get_many(["I_widgets_1"])["I_widgets_1"]
    assert evidence.availability is EvidenceAvailability.NOT_FETCHED
    assert evidence.labels == (ResolutionLabel.NOT_CHECKED,)
    assert evidence.items == ()

    audited_provider = StoredEvidenceProvider(
        evidence_db,
        audited_repositories=("astral-sh/uv", "example/widgets"),
    )
    audited = audited_provider.get_many(["I_widgets_1"])["I_widgets_1"]
    assert audited.availability is EvidenceAvailability.COMPLETE
    assert ResolutionLabel.DOCUMENTED_EXPLANATION in audited.labels


def test_only_audited_repositories_show_evidence_by_default() -> None:
    assert DEFAULT_AUDITED_REPOSITORIES == ("astral-sh/uv", "astral-sh/ruff")


def _disable_all_comment_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        rules,
        "DISABLED_COMMENT_KINDS",
        frozenset(
            {
                CommentKind.FIX_REFERENCE,
                CommentKind.WORKAROUND,
                CommentKind.EXPLANATION,
                CommentKind.DECLINED,
            }
        ),
    )


def test_latest_neutral_comments_are_shown_newest_first_regardless_of_a_rule_match(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_all_comment_kinds(monkeypatch)
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_rule",
        body="As a workaround, run `uv pip install pkg==1.0.0`.",
        author_association="NONE",
        created_at=datetime(2025, 1, 1, 0, 1, tzinfo=UTC),
    )
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_team",
        body="I can reproduce this with the attached sample project.",
        author_association="MEMBER",
        created_at=datetime(2025, 1, 1, 0, 4, tzinfo=UTC),
    )
    evidence = _evidence(evidence_db, 1)
    comments = [item for item in evidence.items if item.comment is not None]
    assert [item.comment.node_id for item in comments if item.comment] == ["C_team", "C_rule"]
    assert all(item.comment.kind is CommentKind.UNCLASSIFIED for item in comments if item.comment)


def test_latest_neutral_comments_keep_at_most_three(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_all_comment_kinds(monkeypatch)
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    for index in range(14):
        seed_comment(
            evidence_db,
            issue_id,
            node_id=f"C_{index}",
            body=f"I can reproduce this with the sample project, attempt {index}.",
            author_association="MEMBER",
            created_at=datetime(2025, 1, 1, 0, index, tzinfo=UTC),
        )
    evidence = _evidence(evidence_db, 1)
    comment_items = [item for item in evidence.items if item.comment is not None]
    assert [item.comment.node_id for item in comment_items if item.comment] == [
        "C_13",
        "C_12",
        "C_11",
    ]
    assert evidence.items_total == 14
    assert evidence.truncated is True


@pytest.mark.parametrize(
    ("body", "author_association", "author_kind", "is_minimized", "shown"),
    [
        ("Thanks for following up!", "NONE", "user", False, True),
        ("", "MEMBER", "user", False, False),
        ("> quoted\n<!-- hidden HTML -->", "MEMBER", "user", False, False),
        ("> quoted\nA real detail follows.", "NONE", "user", False, True),
        ("This is a bot comment.", "MEMBER", "bot", False, False),
        ("This comment was minimized.", "MEMBER", "user", True, False),
    ],
)
def test_neutral_comment_eligibility_does_not_use_length_or_author_role(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    author_association: str,
    author_kind: str,
    is_minimized: bool,
    shown: bool,
) -> None:
    _disable_all_comment_kinds(monkeypatch)
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_substance",
        body=body,
        author_association=author_association,
        author_kind=author_kind,
        is_minimized=is_minimized,
    )
    evidence = _evidence(evidence_db, 1)
    assert any(item.comment is not None for item in evidence.items) is shown
    assert evidence.items_total == (1 if shown else 0)


def test_latest_neutral_comments_break_created_at_ties_by_node_id(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_all_comment_kinds(monkeypatch)
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(evidence_db, issue_id, node_id="C_a", body="Older comment.", created_at=T1)
    seed_comment(evidence_db, issue_id, node_id="C_c", body="Matching time.", created_at=T2)
    seed_comment(evidence_db, issue_id, node_id="C_b", body="Matching time.", created_at=T2)
    evidence = _evidence(evidence_db, 1)
    assert [item.comment.node_id for item in evidence.items if item.comment is not None] == [
        "C_b",
        "C_c",
        "C_a",
    ]


def test_latest_neutral_comments_do_not_depend_on_classification(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_all_comment_kinds(monkeypatch)
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    for index in range(4):
        seed_comment(
            evidence_db,
            issue_id,
            node_id=f"C_{index}",
            body=f"As a workaround, run `uv pip install pkg=={index}.0.0`.",
            created_at=datetime(2025, 1, 1, 0, index, tzinfo=UTC),
        )

    def shown(evidence: IssueEvidence) -> list[tuple[str, str, bool]]:
        return [
            (item.comment.node_id, item.comment.excerpt, item.comment.excerpt_truncated)
            for item in evidence.items
            if item.comment is not None
        ]

    before = shown(_evidence(evidence_db, 1))

    def other_assessment(*args: object, **kwargs: object) -> rules.CommentAssessment:
        return rules.CommentAssessment(
            kind=CommentKind.DECLINED,
            excerpt="a different excerpt",
            excerpt_truncated=True,
            problem_remains=True,
        )

    monkeypatch.setattr(evidence_provider, "assess_comment", other_assessment)
    assert shown(_evidence(evidence_db, 1)) == before


def test_bot_comment_is_not_eligible_even_when_a_classifier_accepts_it(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_all_comment_kinds(monkeypatch)
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    seed_comment(
        evidence_db, issue_id, node_id="C_user", body="A real user comment.", created_at=T1
    )
    seed_comment(
        evidence_db,
        issue_id,
        node_id="C_bot",
        body="A newer bot comment should never be eligible.",
        author_kind="bot",
        created_at=T2,
    )

    def accepts_everything(*args: object, **kwargs: object) -> rules.CommentAssessment:
        return rules.CommentAssessment(
            kind=CommentKind.UNCLASSIFIED,
            excerpt="ignored",
            excerpt_truncated=False,
            problem_remains=False,
        )

    monkeypatch.setattr(evidence_provider, "assess_comment", accepts_everything)
    evidence = _evidence(evidence_db, 1)
    assert [item.comment.node_id for item in evidence.items if item.comment is not None] == [
        "C_user"
    ]
    assert evidence.items_total == 1


@pytest.mark.parametrize("long", [False, True])
def test_neutral_comment_excerpt_starts_at_the_beginning(
    evidence_db: Engine,
    monkeypatch: pytest.MonkeyPatch,
    long: bool,
) -> None:
    _disable_all_comment_kinds(monkeypatch)
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id)
    body = "The opening sentence must be shown. As a workaround, run `uv pip install pkg==1.0.0`."
    if long:
        body += " " + "x" * 700
    seed_comment(evidence_db, issue_id, node_id="C_start", body=body)
    evidence = _evidence(evidence_db, 1)
    comment = next(item.comment for item in evidence.items if item.comment is not None)
    assert comment.excerpt.startswith("The opening sentence must be shown.")
    assert comment.excerpt_truncated is long
    assert len(comment.excerpt) <= 400


def test_complete_state_is_incomplete_when_not_all_comments_are_stored(
    evidence_db: Engine,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(evidence_db, repository_id=repository_id, number=1)
    seed_state(evidence_db, issue_id, comments_total=3, comments_stored=2)
    evidence = _evidence(evidence_db, 1)
    assert evidence.availability is EvidenceAvailability.INCOMPLETE


@pytest.mark.parametrize(
    "body",
    [
        "Yup, the issue is resolved. You should open a new issue "
        "if you're facing the same problem.",
        "I would expect it to be fixed by #30 too, but let me know "
        "if it's not resolved in the next release.",
    ],
    ids=["11406", "14860"],
)
def test_documented_later_team_contradiction_withholds_closed_by(
    evidence_db: Engine,
    body: str,
) -> None:
    repository_id = seed_repository(evidence_db)
    issue_id = seed_issue(
        evidence_db,
        repository_id=repository_id,
        number=1,
        state="CLOSED",
        state_reason="COMPLETED",
    )
    seed_state(evidence_db, issue_id, last_closed_at=T2)
    pull_request_id = seed_pull_request(evidence_db, "PR_fix", number=30, merged_at=T2)
    seed_link(
        evidence_db,
        issue_id,
        pull_request_id,
        relation="closing",
        source="closed_event",
        source_key="CE_fix",
        linked_at=T2,
    )
    assert ResolutionLabel.CLOSED_BY_MERGED_PR in _evidence(evidence_db, 1).labels
    seed_comment(evidence_db, issue_id, node_id="C_contradicts", body=body, created_at=T3)
    evidence = _evidence(evidence_db, 1)
    assert ResolutionLabel.CLOSED_BY_MERGED_PR not in evidence.labels
    assert ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX in evidence.labels
    assert any(item.comment is not None for item in evidence.items)
