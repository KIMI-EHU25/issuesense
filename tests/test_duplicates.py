from dataclasses import fields

from issuesense.domain import LinkSource, MarkerRole, TargetKind
from issuesense.duplicates import DuplicateLink, build_duplicate_links
from tests.factories import (
    T0,
    T1,
    T2,
    T3,
    T4,
    make_closed_duplicate,
    make_issue,
    make_marked,
    make_target,
    make_unmarked,
)


def _by_source(links: tuple[DuplicateLink, ...], source: LinkSource) -> list[DuplicateLink]:
    return [link for link in links if link.source is source]


def test_one_current_link_takes_metadata_from_matching_mark_event() -> None:
    target = make_target(2, node_id="I_target2", created_at=T0)
    links = build_duplicate_links(
        make_issue(
            duplicate_of=target,
            timeline=(make_marked("M1", T1, target),),
        )
    )
    assert len(links) == 2
    field_link = _by_source(links, LinkSource.ISSUE_DUPLICATE_OF)[0]
    event_link = _by_source(links, LinkSource.MARKED_AS_DUPLICATE_EVENT)[0]
    assert field_link.is_current
    assert field_link.target_kind is TargetKind.ISSUE
    assert field_link.canonical_number == 2
    assert field_link.marker_role is MarkerRole.ISSUE_AUTHOR
    assert field_link.marked_at == T1
    assert event_link.is_current is False
    assert event_link.marked_at == T1
    assert event_link.removed_at is None
    assert event_link.marker_role is MarkerRole.ISSUE_AUTHOR
    assert event_link.evidence_event_id == "M1"


def test_unmarked_event_populates_removed_at_on_its_mark_row() -> None:
    target = make_target(2)
    links = build_duplicate_links(
        make_issue(
            timeline=(
                make_marked("M1", T1, target),
                make_unmarked("U1", T2, target),
            )
        )
    )
    assert len(links) == 1
    link = links[0]
    assert link.source is LinkSource.MARKED_AS_DUPLICATE_EVENT
    assert link.is_current is False
    assert link.marked_at == T1
    assert link.removed_at == T2
    assert link.removed_event_id == "U1"


def test_moved_to_another_issue_keeps_the_earlier_target() -> None:
    old_target = make_target(2, node_id="I_old")
    new_target = make_target(3, node_id="I_new")
    links = build_duplicate_links(
        make_issue(
            duplicate_of=new_target,
            timeline=(
                make_marked("M1", T1, old_target),
                make_unmarked("U1", T2, old_target),
                make_marked("M2", T3, new_target),
            ),
        )
    )
    old_link = next(link for link in links if link.canonical_number == 2)
    new_link = next(
        link
        for link in links
        if link.source is LinkSource.MARKED_AS_DUPLICATE_EVENT and link.canonical_number == 3
    )
    current_link = _by_source(links, LinkSource.ISSUE_DUPLICATE_OF)[0]
    assert old_link.is_current is False
    assert old_link.removed_at == T2
    assert new_link.is_current is False
    assert new_link.removed_at is None
    assert current_link.canonical_number == 3
    assert current_link.is_current is True
    assert current_link.marked_at == T3


def test_newer_target_is_retained() -> None:
    newer_target = make_target(99, created_at=T4)
    issue = make_issue(duplicate_of=newer_target, created_at=T0)
    links = build_duplicate_links(issue)
    assert len(links) == 1
    assert links[0].canonical_created_at == T4
    assert links[0].canonical_created_at is not None
    assert links[0].canonical_created_at > issue.created_at


def test_other_repository_target_is_retained() -> None:
    external = make_target(7, repository="other/project")
    links = build_duplicate_links(make_issue(duplicate_of=external))
    assert links[0].canonical_repository == "other/project"
    assert links[0].target_kind is TargetKind.ISSUE
    assert links[0].is_current


def test_missing_and_non_issue_targets_are_countable_rows() -> None:
    non_issue = make_target(1, typename="PullRequest")
    links = build_duplicate_links(
        make_issue(
            timeline=(
                make_marked("M_missing", T1, None),
                make_marked("M_other_type", T2, non_issue),
            )
        )
    )
    missing = next(link for link in links if link.evidence_event_id == "M_missing")
    other_type = next(link for link in links if link.evidence_event_id == "M_other_type")
    assert missing.target_kind is TargetKind.MISSING
    assert missing.canonical_node_id is None
    assert other_type.target_kind is TargetKind.NOT_ISSUE
    assert other_type.target_typename == "PullRequest"
    assert other_type.canonical_node_id is None


def test_marker_roles_are_classified_without_storing_logins() -> None:
    target = make_target(2)
    links = build_duplicate_links(
        make_issue(
            timeline=(
                make_marked("M_author", T1, target),
                make_marked(
                    "M_other",
                    T1,
                    target,
                    actor_login="another-person",
                    actor_typename="User",
                ),
                make_marked(
                    "M_bot",
                    T1,
                    target,
                    actor_login="dependabot[bot]",
                    actor_typename="Bot",
                ),
                make_marked(
                    "M_unknown",
                    T1,
                    target,
                    actor_login=None,
                    actor_typename=None,
                ),
            )
        )
    )
    by_event = {link.evidence_event_id: link.marker_role for link in links}
    assert by_event["M_author"] is MarkerRole.ISSUE_AUTHOR
    assert by_event["M_other"] is MarkerRole.OTHER_USER
    assert by_event["M_bot"] is MarkerRole.BOT
    assert by_event["M_unknown"] is MarkerRole.UNKNOWN
    column_names = {item.name for item in fields(DuplicateLink)}
    assert not any("login" in name for name in column_names)


def test_closed_event_duplicate_is_recorded_as_its_own_source() -> None:
    target = make_target(2)
    links = build_duplicate_links(
        make_issue(
            duplicate_of=target,
            timeline=(make_closed_duplicate("C1", T1, target),),
        )
    )
    closed = _by_source(links, LinkSource.CLOSED_EVENT_DUPLICATE_OF)[0]
    assert closed.is_current is False
    assert closed.marked_at == T1
    assert closed.marker_role is MarkerRole.ISSUE_AUTHOR
    current_row = _by_source(links, LinkSource.ISSUE_DUPLICATE_OF)[0]
    assert current_row.is_current is True
    assert current_row.marked_at == T1
    assert current_row.marker_role is MarkerRole.ISSUE_AUTHOR


def test_current_field_decides_is_current_for_event_rows() -> None:
    old_target = make_target(2)
    current_target = make_target(3)
    links = build_duplicate_links(
        make_issue(
            duplicate_of=current_target,
            timeline=(make_marked("M_old", T1, old_target),),
        )
    )
    old_event = next(link for link in links if link.evidence_event_id == "M_old")
    assert old_event.is_current is False
    assert _by_source(links, LinkSource.ISSUE_DUPLICATE_OF)[0].is_current is True


def test_latest_mark_or_close_event_supplies_current_row_metadata() -> None:
    target = make_target(2)
    links = build_duplicate_links(
        make_issue(
            duplicate_of=target,
            timeline=(
                make_marked("M1", T1, target, actor_login="author1"),
                make_marked(
                    "M2",
                    T2,
                    target,
                    actor_login="someone-else",
                    actor_typename="User",
                ),
                make_closed_duplicate(
                    "C3",
                    T3,
                    target,
                    actor_login="someone-else",
                    actor_typename="User",
                ),
            ),
        )
    )
    current_rows = [link for link in links if link.is_current]
    assert len(current_rows) == 1
    current = current_rows[0]
    assert current.source is LinkSource.ISSUE_DUPLICATE_OF
    assert current.marked_at == T3
    assert current.marker_role is MarkerRole.OTHER_USER
    assert all(not link.is_current for link in links if link is not current)
