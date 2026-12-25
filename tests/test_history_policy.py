from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from issuesense.evaluation.corpus import IssueRecord, TextState, apply_r6_history
from issuesense.evaluation.history_policy import classify_unrecorded_change

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def _issue(
    bodies: tuple[TextState, ...], current: str, *, edited: datetime | None = None
) -> IssueRecord:
    return IssueRecord(
        number=1,
        created_at=T0,
        current_title="title",
        current_body=current,
        title_versions=(TextState(T0, 0, "title", False),),
        body_versions=bodies,
        last_edited_at=edited,
    )


def _versions(count: int) -> tuple[TextState, ...]:
    return tuple(TextState(T0 + timedelta(days=i), i, f"v{i}", False) for i in range(count))


def test_only_checkboxes_are_accepted() -> None:
    assert classify_unrecorded_change("- [ ] item", "- [x] item", "o/r", {})[0] == "checkbox"


def test_only_same_issue_full_name_references_are_accepted() -> None:
    assert (
        classify_unrecorded_change("see #7", "see o/r#7", "o/r", {})[0]
        == "full name of the same issue"
    )


def test_mixed_checkbox_and_references_are_accepted() -> None:
    cat, moved = classify_unrecorded_change(
        "o/r#7\n#9\n- [ ] item",
        "o/ty#8\no/r#9\n- [x] item",
        "o/r",
        {"o/r#7": "o/ty#8"},
    )
    assert cat == "checkbox + full name of the same issue + moved issue"
    assert moved == (("o/r#7", "o/ty#8"),)


@pytest.mark.parametrize(
    ("old", "new", "conf"),
    [
        ("- [ ] item", "- [x] item changed", {}),
        ("see #7", "see o/r#7 ok", {}),
        ("```\n- [ ] x\n```", "```\n- [x] x\n```", {}),
        ("`- [ ] #7`", "`- [x] #8`", {}),
        ("text \n", "text\n", {}),
        ("see #7", "see #8", {}),
        ("see o/r#7", "see o/ty#8", {}),
    ],
)
def test_unrecorded_exception_rejects_substantive_or_unconfirmed_changes(
    old: str, new: str, conf: dict[str, str]
) -> None:
    assert classify_unrecorded_change(old, new, "o/r", conf)[0] == "unexplained"


def test_confirmed_moved_address_is_accepted() -> None:
    cat, moved = classify_unrecorded_change("see o/r#7", "see o/ty#8", "o/r", {"o/r#7": "o/ty#8"})
    assert cat == "moved issue"
    assert moved == (("o/r#7", "o/ty#8"),)


def test_known_hole_is_not_closed_by_the_unrecorded_exception() -> None:
    bodies = _versions(100)
    issue = _issue(bodies, bodies[-1].text or "", edited=bodies[-1].valid_from)
    changed = replace(issue, current_body="- [x] " + (issue.current_body or ""))
    # The 100-version cap is a hole even when the last stored checkbox difference is allowed.
    result, report = apply_r6_history((changed,), "o/r", {})
    record = result[0]
    assert record.history_holes
    assert report["limit_100_fields"] == 1
    start, end = record.history_holes[0][1], record.history_holes[0][2]
    assert start == bodies[0].valid_from and end == bodies[1].valid_from
    assert record.text_before("body", start + timedelta(milliseconds=1)) == ""
    # The original creation query remains available.
    creation = record.creation_state("body")
    assert creation is not None
    assert creation.text == bodies[0].text


def test_hole_borders_before_inside_at_and_after() -> None:
    bodies = _versions(100)
    issue, _ = apply_r6_history((_issue(bodies, bodies[-1].text or ""),), "o/r", {})
    record = issue[0]
    start, end = record.history_holes[0][1], record.history_holes[0][2]
    assert end is not None
    assert record.text_before("body", start - timedelta(microseconds=1)) == ""
    assert record.text_before("body", start) == ""
    assert record.text_before("body", start + timedelta(days=1)) == ""
    assert record.text_before("body", end) == ""
    assert record.text_before("body", end + timedelta(microseconds=1)) == bodies[1].text


def test_exactly_99_versions_has_no_cap_hole_and_100_does() -> None:
    nine_nine, _ = apply_r6_history((_issue(_versions(99), "v98"),), "o/r", {})
    hundred, _ = apply_r6_history((_issue(_versions(100), "v99"),), "o/r", {})
    assert nine_nine[0].history_holes == ()
    assert len(hundred[0].history_holes) == 1


def test_edit_time_later_than_newest_stored_version_makes_body_unexplained() -> None:
    bodies = _versions(3)
    issue = _issue(bodies, "new text", edited=bodies[-1].valid_from + timedelta(days=1))
    result, report = apply_r6_history((issue,), "o/r", {})
    categories = report["categories_by_repository"]
    assert isinstance(categories, dict)
    assert categories["o/r"] == {"unexplained": 1}
    assert result[0].history_holes == (("body", bodies[-1].valid_from, None),)


def test_unknown_hole_after_newest_version_keeps_earlier_versions_available() -> None:
    bodies = _versions(3)
    issue, _ = apply_r6_history(
        (_issue(bodies, "new text", edited=bodies[-1].valid_from),), "o/r", {}
    )
    record = issue[0]
    start, end = record.history_holes[0][1], record.history_holes[0][2]
    assert end is None
    assert record.text_before("body", start - timedelta(microseconds=1)) == bodies[-2].text
    assert record.text_before("body", start) == bodies[-2].text
    assert record.text_before("body", start + timedelta(microseconds=1)) == ""
