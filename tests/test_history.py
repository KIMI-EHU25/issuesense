from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from issuesense.domain import RecoveryStatus, TextField, TextSource
from issuesense.errors import GitHubSchemaError
from issuesense.github.models import TimelineEvent
from issuesense.history import (
    build_text_history,
    issue_content_digest,
    text_valid_at,
)
from tests.factories import T0, T1, T2, T4, make_edit, make_issue, make_rename


def test_never_edited_is_unchanged_for_both_fields() -> None:
    result = build_text_history(make_issue())
    assert result.title_recovery is RecoveryStatus.UNCHANGED
    assert result.body_recovery is RecoveryStatus.UNCHANGED
    assert {(version.field, version.source) for version in result.versions} == {
        (TextField.TITLE, TextSource.CURRENT),
        (TextField.BODY, TextSource.CURRENT),
    }
    assert {version.valid_from for version in result.versions} == {T0}


def test_one_edit_recovers_body() -> None:
    issue = make_issue(
        body="version one",
        edits=(make_edit("E1", T0, "version one"),),
        last_edited_at=T0,
    )
    result = build_text_history(issue)
    assert result.body_recovery is RecoveryStatus.RECOVERED
    assert [v.text for v in result.versions if v.field is TextField.BODY] == ["version one"]
    assert result.title_recovery is RecoveryStatus.UNCHANGED


def test_many_edits_are_sorted_and_recovered() -> None:
    edits = (
        make_edit("E3", T2, "version three"),
        make_edit("E1", T0, "version one"),
        make_edit("E2", T1, "version two"),
    )
    result = build_text_history(make_issue(body="version three", edits=edits))
    body_versions = [v for v in result.versions if v.field is TextField.BODY]
    assert result.body_recovery is RecoveryStatus.RECOVERED
    assert [v.valid_from for v in body_versions] == [T0, T1, T2]
    assert [v.text for v in body_versions] == ["version one", "version two", "version three"]
    assert all(v.source is TextSource.EDIT for v in body_versions)
    assert [v.upstream_event_id for v in body_versions] == ["E1", "E2", "E3"]


def test_null_diff_is_a_gap_and_makes_history_incomplete() -> None:
    edits = (
        make_edit("E1", T0, "version one"),
        make_edit("E2", T1, None),
        make_edit("E3", T2, "version three"),
    )
    result = build_text_history(make_issue(body="version three", edits=edits))
    body_versions = [v for v in result.versions if v.field is TextField.BODY]
    assert result.body_recovery is RecoveryStatus.INCOMPLETE
    assert [(v.text, v.is_gap) for v in body_versions] == [
        ("version one", False),
        (None, True),
        ("version three", False),
    ]


def test_deleted_revision_stores_a_gap_not_its_text() -> None:
    edits = (
        make_edit("E1", T0, "version one"),
        make_edit("E2", T1, "DO NOT STORE THIS", deleted_at=T2),
        make_edit("E3", T2, "version three"),
    )
    result = build_text_history(make_issue(body="version three", edits=edits))
    assert result.body_recovery is RecoveryStatus.INCOMPLETE
    deleted = next(v for v in result.versions if v.upstream_event_id == "E2")
    assert deleted.is_gap
    assert deleted.text is None
    assert all(v.text != "DO NOT STORE THIS" for v in result.versions)


def test_body_is_unavailable_when_creation_time_is_not_found() -> None:
    result = build_text_history(
        make_issue(edits=(make_edit("E1", T1, "version two"),), body="version two")
    )
    assert result.body_recovery is RecoveryStatus.UNAVAILABLE
    body_versions = [v for v in result.versions if v.field is TextField.BODY]
    assert body_versions[0].valid_from == T0
    assert body_versions[0].is_gap
    assert body_versions[0].text is None


def test_body_is_unavailable_when_edited_but_no_edit_entries_exist() -> None:
    result = build_text_history(make_issue(last_edited_at=T1, edits=()))
    assert result.body_recovery is RecoveryStatus.UNAVAILABLE
    body = next(v for v in result.versions if v.field is TextField.BODY)
    assert body.is_gap and body.text is None


def test_body_is_incomplete_when_latest_revision_differs_from_current() -> None:
    result = build_text_history(
        make_issue(edits=(make_edit("E1", T0, "old current"),), body="different current")
    )
    assert result.body_recovery is RecoveryStatus.INCOMPLETE


def test_body_is_incomplete_when_edits_were_not_all_fetched() -> None:
    result = build_text_history(
        make_issue(
            edits=(make_edit("E1", T0, "version one"),),
            body="version one",
            edits_complete=False,
            edits_has_next=True,
        )
    )
    assert result.body_recovery is RecoveryStatus.INCOMPLETE


def test_one_rename_recovers_title_with_initial_version_at_creation() -> None:
    issue = make_issue(
        title="Second title",
        timeline=(make_rename("R1", T1, "First title", "Second title"),),
    )
    result = build_text_history(issue)
    title_versions = [v for v in result.versions if v.field is TextField.TITLE]
    assert result.title_recovery is RecoveryStatus.RECOVERED
    assert [(v.valid_from, v.text) for v in title_versions] == [
        (T0, "First title"),
        (T1, "Second title"),
    ]
    assert all(v.source is TextSource.RENAME for v in title_versions)
    assert [v.upstream_event_id for v in title_versions] == ["R1", "R1"]


def test_many_renames_recover_a_consistent_title_chain() -> None:
    timeline = (
        make_rename("R1", T1, "First title", "Second title"),
        make_rename("R2", T2, "Second title", "Third title"),
    )
    result = build_text_history(make_issue(title="Third title", timeline=timeline))
    assert result.title_recovery is RecoveryStatus.RECOVERED
    assert [v.text for v in result.versions if v.field is TextField.TITLE] == [
        "First title",
        "Second title",
        "Third title",
    ]


def test_broken_rename_chain_is_incomplete() -> None:
    timeline = (
        make_rename("R1", T1, "First title", "Second title"),
        make_rename("R2", T2, "Different previous", "Third title"),
    )
    result = build_text_history(make_issue(title="Third title", timeline=timeline))
    assert result.title_recovery is RecoveryStatus.INCOMPLETE
    assert any(v.text == "First title" for v in result.versions)


def test_title_is_incomplete_when_last_rename_does_not_match_current_title() -> None:
    result = build_text_history(
        make_issue(
            title="Unexpected current title",
            timeline=(make_rename("R1", T1, "First title", "Second title"),),
        )
    )
    assert result.title_recovery is RecoveryStatus.INCOMPLETE


def test_title_is_unavailable_without_creation_title() -> None:
    result = build_text_history(
        make_issue(
            title="Second title",
            timeline=(make_rename("R1", T1, None, "Second title"),),
        )
    )
    assert result.title_recovery is RecoveryStatus.UNAVAILABLE
    title_versions = [v for v in result.versions if v.field is TextField.TITLE]
    assert title_versions[0].is_gap
    assert title_versions[0].text is None


def test_title_with_missing_timeline_page_never_treats_current_as_original() -> None:
    result = build_text_history(make_issue(timeline_complete=False))
    assert result.title_recovery is RecoveryStatus.UNAVAILABLE
    title_versions = [v for v in result.versions if v.field is TextField.TITLE]
    assert len(title_versions) == 1
    assert title_versions[0].is_gap
    assert title_versions[0].text is None


def test_title_with_creation_title_and_missing_timeline_page_is_incomplete() -> None:
    result = build_text_history(
        make_issue(
            title="Second title",
            timeline=(make_rename("R1", T1, "First title", "Second title"),),
            timeline_complete=False,
            timeline_has_next=True,
        )
    )
    assert result.title_recovery is RecoveryStatus.INCOMPLETE


def test_title_and_body_recovery_are_independent() -> None:
    titled = make_issue(
        title="Second title",
        timeline=(make_rename("R1", T1, "First title", "Second title"),),
        last_edited_at=T1,
        edits=(),
    )
    result = build_text_history(titled)
    assert result.title_recovery is RecoveryStatus.RECOVERED
    assert result.body_recovery is RecoveryStatus.UNAVAILABLE

    edited = make_issue(
        edits=(make_edit("E1", T0, "version one"),),
        body="version one",
        timeline_complete=False,
    )
    result = build_text_history(edited)
    assert result.body_recovery is RecoveryStatus.RECOVERED
    assert result.title_recovery is RecoveryStatus.UNAVAILABLE


def test_text_valid_at_rebuilds_earlier_versions() -> None:
    issue = make_issue(
        title="Third title",
        body="version three",
        edits=(
            make_edit("E1", T0, "version one"),
            make_edit("E2", T1, "version two"),
            make_edit("E3", T2, "version three"),
        ),
        timeline=(
            make_rename("R1", T1, "First title", "Second title"),
            make_rename("R2", T2, "Second title", "Third title"),
        ),
    )
    result = build_text_history(issue)
    assert text_valid_at(result.versions, TextField.TITLE, T0) == (False, "First title")
    assert text_valid_at(result.versions, TextField.TITLE, T1) == (False, "Second title")
    assert text_valid_at(result.versions, TextField.BODY, T1) == (False, "version two")
    assert text_valid_at(result.versions, TextField.BODY, T0 - timedelta(seconds=1)) == (True, None)


def test_content_digest_normalizes_crlf_and_labels_but_excludes_updated_at() -> None:
    first = make_issue(
        title="Line endings",
        body="line one\r\nline two",
        labels=("bug", "area"),
        updated_at=T1,
    )
    second = replace(
        first,
        body="line one\nline two",
        labels=("area", "bug"),
        updated_at=T4,
    )
    assert _digest(first) == _digest(second)
    assert _digest(first) != _digest(replace(first, state="CLOSED", closed_at=T4))
    assert _digest(first) != _digest(replace(first, number=999))
    assert _digest(first) != _digest(replace(first, labels=("bug",)))


def test_unknown_timeline_typename_is_rejected_not_ignored() -> None:
    issue = make_issue(
        timeline=(
            TimelineEvent(
                typename="RENAMED_TITLE_EVENT",
                node_id="R1",
                created_at=T1,
                previous_title="First title",
                current_title="Second title",
            ),
        )
    )
    with pytest.raises(GitHubSchemaError):
        build_text_history(issue)


def test_edit_cap_of_one_hundred_makes_body_incomplete() -> None:
    edits = tuple(make_edit(f"E{i}", T0 + timedelta(minutes=i), f"version {i}") for i in range(100))
    result = build_text_history(make_issue(edits=edits, body="version 99", edits_total_count=100))
    assert result.body_recovery is RecoveryStatus.INCOMPLETE


def test_edit_total_count_mismatch_makes_body_incomplete() -> None:
    result = build_text_history(
        make_issue(
            edits=(make_edit("E1", T0, "version one"),),
            body="version one",
            edits_total_count=2,
        )
    )
    assert result.body_recovery is RecoveryStatus.INCOMPLETE


def test_timeline_total_count_mismatch_makes_title_incomplete() -> None:
    result = build_text_history(
        make_issue(
            title="Second title",
            timeline=(make_rename("R1", T1, "First title", "Second title"),),
            timeline_total_count=2,
        )
    )
    assert result.title_recovery is RecoveryStatus.INCOMPLETE


def test_same_timestamp_body_versions_keep_github_order_and_latest_sequence() -> None:
    newer = make_edit("E_a", T0, "after")
    older = make_edit("E_z", T0, "before")
    result = build_text_history(make_issue(body="after", edits=(newer, older), edits_total_count=2))
    body_versions = [v for v in result.versions if v.field is TextField.BODY]
    assert result.body_recovery is RecoveryStatus.RECOVERED
    assert [v.text for v in body_versions] == ["before", "after"]
    assert [v.sequence for v in body_versions] == [0, 1]
    assert text_valid_at(result.versions, TextField.BODY, T0) == (False, "after")


def test_same_timestamp_title_versions_preserve_chain_and_latest_sequence() -> None:
    result = build_text_history(
        make_issue(
            title="Third title",
            timeline=(
                make_rename("R_z", T1, "First title", "Second title"),
                make_rename("R_a", T1, "Second title", "Third title"),
            ),
            timeline_total_count=2,
        )
    )
    title_versions = [v for v in result.versions if v.field is TextField.TITLE]
    assert result.title_recovery is RecoveryStatus.RECOVERED
    assert [v.text for v in title_versions] == [
        "First title",
        "Second title",
        "Third title",
    ]
    assert [v.sequence for v in title_versions] == [0, 1, 2]
    assert text_valid_at(result.versions, TextField.TITLE, T1) == (False, "Third title")


def _digest(issue: object) -> str:
    from issuesense.github.models import IssueData

    assert isinstance(issue, IssueData)
    return issue_content_digest(issue)
