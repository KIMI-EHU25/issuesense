from __future__ import annotations

from datetime import UTC, datetime

import pytest

from issuesense.contracts import AuthorRole, CommentKind
from issuesense.evidence import rules
from issuesense.evidence.rules import (
    RULES_VERSION,
    CommentAssessment,
    assess_comment,
    author_role_from,
    clean_comment_text,
    extract_pr_references,
    is_problem_remains,
)


def _assess(
    body: str,
    *,
    role: AuthorRole = AuthorRole.MEMBER,
    state: str = "OPEN",
    state_reason: str | None = None,
    merged: tuple[tuple[str, int], ...] = (("astral-sh/uv", 3144),),
    comment_created_at: datetime | None = None,
    issue_closed_at: datetime | None = None,
) -> CommentAssessment | None:
    return assess_comment(
        body,
        role=role,
        issue_state=state,
        issue_state_reason=state_reason,
        default_repository="astral-sh/uv",
        merged_pull_requests=merged,
        comment_created_at=comment_created_at,
        issue_closed_at=issue_closed_at,
    )


def test_rules_version_is_stable() -> None:
    assert RULES_VERSION == "1.2"


def test_author_role_mapping_and_team_definition() -> None:
    assert author_role_from("OWNER", "user") is AuthorRole.OWNER
    assert author_role_from("MEMBER", "user") is AuthorRole.MEMBER
    assert author_role_from("COLLABORATOR", "user") is AuthorRole.COLLABORATOR
    assert author_role_from("CONTRIBUTOR", "user") is AuthorRole.CONTRIBUTOR
    assert author_role_from("NONE", "user") is AuthorRole.OTHER
    assert author_role_from("NONE", "bot") is AuthorRole.BOT
    assert author_role_from("NONE", "deleted") is AuthorRole.UNKNOWN


def test_clean_removes_quotes_code_and_html_comments() -> None:
    body = (
        "> As a workaround, try the old way\n"
        "```\n"
        "This is because the code block says so\n"
        "```\n"
        "<!-- hidden explanation because -->\n"
        "A real sentence remains."
    )
    cleaned = clean_comment_text(body)
    assert "workaround" not in cleaned
    assert "because the code block" not in cleaned
    assert "hidden explanation" not in cleaned
    assert "A real sentence remains." in cleaned
    assert "[code block]" in cleaned


def test_question_about_workaround_is_not_a_workaround() -> None:
    assessment = _assess("Is there a workaround for this problem?")
    assert assessment is not None
    assert assessment.kind is CommentKind.UNCLASSIFIED


def test_denial_of_workaround_is_not_a_workaround() -> None:
    assessment = _assess("There is no workaround for this problem.")
    assert assessment is not None
    assert assessment.kind is CommentKind.UNCLASSIFIED


def test_affirmative_workaround_counts_from_any_user() -> None:
    assessment = _assess(
        "As a workaround, try installing the older release first: `uv pip install pkg==1.0.0`.",
        role=AuthorRole.CONTRIBUTOR,
    )
    assert assessment is not None
    assert assessment.kind is CommentKind.WORKAROUND
    assert "workaround" in assessment.excerpt.lower()


def test_team_fix_reference_needs_a_stored_merged_pull_request() -> None:
    assessment = _assess("Should be resolved by #3144 let us know if not!")
    assert assessment is not None
    assert assessment.kind is CommentKind.FIX_REFERENCE
    assert "should be resolved by #3144" in assessment.excerpt.lower()

    without_merged = _assess("Should be resolved by #3144 let us know if not!", merged=())
    assert without_merged is not None
    assert without_merged.kind is not CommentKind.FIX_REFERENCE


def test_team_fix_reference_handles_cross_repository_url() -> None:
    assessment = _assess(
        "This is fixed by https://github.com/astral-sh/uv/pull/3144.",
        merged=(("astral-sh/uv", 3144),),
    )
    assert assessment is not None
    assert assessment.kind is CommentKind.FIX_REFERENCE


def test_a_question_about_a_fix_is_not_a_fix_reference() -> None:
    assessment = _assess("Will this be fixed by #3144?")
    assert assessment is not None
    assert assessment.kind is not CommentKind.FIX_REFERENCE


def test_quoted_fix_text_is_removed_before_matching() -> None:
    assessment = _assess("> Should be resolved by #3144\n\nThanks for the update.")
    assert assessment is not None
    assert assessment.kind is CommentKind.UNCLASSIFIED


def test_email_reply_boilerplate_is_not_an_explanation() -> None:
    body = (
        "Thanks for the report.\n\n"
        "On Tue, Jan 1, 2025 at 10:00 AM Someone wrote:\n"
        "> quoted text\n\n"
        "—Reply to this email directly, view it on GitHub.\n"
        "You are receiving this because you were mentioned."
    )
    assessment = _assess(body)
    assert assessment is not None
    assert assessment.kind is CommentKind.UNCLASSIFIED


def test_first_person_reflection_is_not_an_explanation() -> None:
    assessment = _assess(
        "I hadn't thought of that, because the error is coming from another package."
    )
    assert assessment is not None
    assert assessment.kind is CommentKind.UNCLASSIFIED


def test_bot_comment_is_ignored() -> None:
    assert _assess("As a workaround, do the thing.", role=AuthorRole.BOT) is None


def test_ordinary_user_fix_suggestion_stays_unclassified() -> None:
    assessment = _assess(
        "I think this should be fixed by #3144.",
        role=AuthorRole.OTHER,
    )
    assert assessment is not None
    assert assessment.kind is CommentKind.UNCLASSIFIED


def test_explanation_is_for_team_comments() -> None:
    assessment = _assess(
        "This happens because uv resolves the dependency before creating the environment."
    )
    assert assessment is not None
    assert assessment.kind is CommentKind.EXPLANATION
    assert "because" in assessment.excerpt.lower()
    user = _assess(
        "This happens because uv resolves the dependency,",
        role=AuthorRole.OTHER,
    )
    assert user is not None
    assert user.kind is CommentKind.UNCLASSIFIED


def test_declined_needs_a_reason_comment_on_a_not_planned_issue() -> None:
    with_reason = _assess(
        "We won't add this because it is out of scope.",
        state="CLOSED",
        state_reason="NOT_PLANNED",
    )
    assert with_reason is not None
    assert with_reason.kind is CommentKind.DECLINED
    without_reason = _assess(
        "Thanks for the report.",
        state="CLOSED",
        state_reason="NOT_PLANNED",
    )
    assert without_reason is not None
    assert without_reason.kind is CommentKind.UNCLASSIFIED
    completed = _assess(
        "We won't add this because it is out of scope.",
        state="CLOSED",
        state_reason="COMPLETED",
    )
    assert completed is not None
    assert completed.kind is not CommentKind.DECLINED


def test_contradiction_is_detected_but_never_a_workaround() -> None:
    assert is_problem_remains("This still happens after the merge.")
    assert is_problem_remains("The problem was not fixed by #3144.")
    assert not is_problem_remains("Is this still happening?")
    assessment = _assess("This still happens after the merge.")
    assert assessment is not None
    assert assessment.problem_remains


def test_hostile_control_characters_are_removed_from_excerpt() -> None:
    body = "Should be resolved by #3144\x00\x01\x1b[31m \u200b let us know."
    assessment = _assess(body)
    assert assessment is not None
    assert assessment.kind is CommentKind.FIX_REFERENCE
    assert "\x00" not in assessment.excerpt
    assert "\x1b" not in assessment.excerpt
    assert "\u200b" not in assessment.excerpt
    assert len(assessment.excerpt) <= 400


def test_pr_reference_extraction() -> None:
    references = extract_pr_references(
        "See #12, other/repo#34 and https://github.com/third/project/pull/56.",
        "astral-sh/uv",
    )
    assert {(ref.repository, ref.number) for ref in references} == {
        ("astral-sh/uv", 12),
        ("other/repo", 34),
        ("third/project", 56),
    }


def test_excerpt_is_bounded() -> None:
    assessment = _assess("As a workaround, " + "x" * 700 + ".")
    assert assessment is not None
    assert len(assessment.excerpt) <= 400
    assert assessment.excerpt_truncated


def test_excerpt_continues_after_the_matched_sentence_into_list_steps() -> None:
    body = (
        "An unrelated introduction. My current workaround is\n"
        "1. Run `uv pip install pkg==1.0.0`\n"
        "2. Run it in a clean directory\n"
        "3. Restart the terminal."
    )
    assessment = _assess(body)
    assert assessment is not None
    assert assessment.kind is CommentKind.WORKAROUND
    assert assessment.excerpt.startswith("My current workaround is")
    assert "1. Run `uv pip install pkg==1.0.0`" in assessment.excerpt
    assert "2. Run it in a clean directory" in assessment.excerpt
    assert "An unrelated introduction" not in assessment.excerpt


def test_list_item_number_does_not_end_the_sentence() -> None:
    assessment = _assess("1. As a workaround, try `--no-project`.")
    assert assessment is not None
    assert assessment.excerpt.startswith("1. As a workaround")


def test_removed_code_block_is_named_in_the_excerpt() -> None:
    body = "As a workaround, run this:\n```sh\nuv venv\n```\nThen retry the command."
    assessment = _assess(body)
    assert assessment is not None
    assert assessment.kind is CommentKind.WORKAROUND
    assert "code block" in assessment.excerpt
    assert "uv venv" not in assessment.excerpt
    assert "Then retry the command." in assessment.excerpt


@pytest.mark.parametrize(
    "body",
    [
        "I'm fine with the workaround for now.",
        "I have my workaround and it is fine.",
        "We have to work around this in our code.",
        "Users need to work around this.",
        "One workaround would be to make this configurable.",
        "Someone suggested a workaround in another issue.",
        "Any workaround would be much appreciated.",
    ],
)
def test_workaround_requires_an_offer_with_something_to_do(body: str) -> None:
    assessment = _assess(body)
    assert assessment is not None
    assert assessment.kind is not CommentKind.WORKAROUND


def test_workaround_with_a_concrete_option_counts() -> None:
    assessment = _assess("As a workaround, use `--no-project`.")
    assert assessment is not None
    assert assessment.kind is CommentKind.WORKAROUND


@pytest.mark.parametrize(
    "body",
    [
        "We don't support man pages yet.",
        "You will need to use `new_in` to put it in the right directory.",
        "I don't know if this is intended to work.",
    ],
)
def test_explanation_needs_a_reason_not_a_bare_limitation_or_guess(body: str) -> None:
    assessment = _assess(body)
    assert assessment is not None
    assert assessment.kind is not CommentKind.EXPLANATION


def test_explanation_with_intended_design_still_counts() -> None:
    assessment = _assess("This is intended because it keeps the cache safe.")
    assert assessment is not None
    assert assessment.kind is CommentKind.EXPLANATION


def test_declined_reason_must_be_near_the_closing() -> None:
    body = "We won't add this because it is out of scope."
    near = _assess(
        body,
        state="CLOSED",
        state_reason="NOT_PLANNED",
        comment_created_at=datetime(2025, 1, 1, tzinfo=UTC),
        issue_closed_at=datetime(2025, 1, 10, tzinfo=UTC),
    )
    assert near is not None
    assert near.kind is CommentKind.DECLINED
    far = _assess(
        body,
        state="CLOSED",
        state_reason="NOT_PLANNED",
        comment_created_at=datetime(2025, 1, 1, tzinfo=UTC),
        issue_closed_at=datetime(2025, 3, 1, tzinfo=UTC),
    )
    assert far is not None
    assert far.kind is not CommentKind.DECLINED


def test_purportedly_earlier_fix_is_not_a_fix_reference() -> None:
    assessment = _assess("This trace looks the same as the one purportedly fixed by #3144.")
    assert assessment is not None
    assert assessment.kind is not CommentKind.FIX_REFERENCE


def test_switch_off_setting_turns_a_kind_into_unclassified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rules, "DISABLED_COMMENT_KINDS", frozenset({CommentKind.WORKAROUND}))
    assert rules.switched_comment_kind(CommentKind.WORKAROUND) is CommentKind.UNCLASSIFIED


def test_beta_switch_off_setting_values() -> None:
    expected = frozenset(
        {
            CommentKind.FIX_REFERENCE,
            CommentKind.WORKAROUND,
            CommentKind.EXPLANATION,
            CommentKind.DECLINED,
        }
    )
    actual = rules.DISABLED_COMMENT_KINDS
    assert actual == expected
