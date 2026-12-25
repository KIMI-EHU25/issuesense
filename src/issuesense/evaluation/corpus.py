"""In-memory text states loaded from the frozen database for evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.evaluation.history_policy import classify_unrecorded_change
from issuesense.models import Issue, IssueTextVersion, Repository


@dataclass(frozen=True)
class TextState:
    valid_from: datetime
    sequence: int
    text: str | None
    is_gap: bool


@dataclass(frozen=True)
class IssueRecord:
    number: int
    created_at: datetime
    current_title: str
    current_body: str | None
    title_versions: tuple[TextState, ...]
    body_versions: tuple[TextState, ...]
    last_edited_at: datetime | None = None
    history_holes: tuple[tuple[str, datetime, datetime | None], ...] = ()

    def creation_state(self, field: str) -> TextState | None:
        versions = self.title_versions if field == "title" else self.body_versions
        at_creation = [version for version in versions if version.valid_from == self.created_at]
        if not at_creation:
            return None
        return min(at_creation, key=lambda version: version.sequence)

    def _in_hole(self, field: str, moment: datetime, *, inclusive: bool) -> bool:
        for hole_field, start, end in self.history_holes:
            if hole_field != field:
                continue
            if inclusive:
                if start <= moment and (end is None or moment < end):
                    return True
            elif start < moment and (end is None or moment <= end):
                return True
        return False

    def state_before(self, field: str, moment: datetime) -> TextState | None:
        if self._in_hole(field, moment, inclusive=False):
            return TextState(valid_from=moment, sequence=10**6, text=None, is_gap=True)
        versions = self.title_versions if field == "title" else self.body_versions
        applicable = [version for version in versions if version.valid_from < moment]
        if not applicable:
            return None
        return max(applicable, key=lambda version: (version.valid_from, version.sequence))

    def state_at_inclusive(self, field: str, moment: datetime) -> TextState | None:
        if self._in_hole(field, moment, inclusive=True):
            return TextState(valid_from=moment, sequence=10**6, text=None, is_gap=True)
        versions = self.title_versions if field == "title" else self.body_versions
        applicable = [version for version in versions if version.valid_from <= moment]
        if not applicable:
            return None
        return max(applicable, key=lambda version: (version.valid_from, version.sequence))

    def text_before(self, field: str, moment: datetime) -> str:
        state = self.state_before(field, moment)
        if state is None or state.is_gap or state.text is None:
            return ""
        return state.text


@dataclass(frozen=True)
class RepositoryCorpus:
    slug: str
    issues: tuple[IssueRecord, ...]
    history_report: dict[str, object] | None = None

    @property
    def by_number(self) -> dict[int, IssueRecord]:
        return {issue.number: issue for issue in self.issues}


def load_corpus(
    engine: Engine,
    slug: str,
    *,
    history_rule: str = "legacy",
    reference_confirmations: Mapping[str, str] | None = None,
) -> RepositoryCorpus:
    owner, separator, name = slug.partition("/")
    if separator != "/" or not owner or not name:
        raise ValueError("repository slug must be owner/name")
    with Session(engine) as session:
        repository = session.scalar(
            select(Repository).where(Repository.owner == owner, Repository.name == name)
        )
        if repository is None:
            raise ValueError(f"repository not stored: {slug}")
        issue_rows = session.scalars(
            select(Issue).where(Issue.repository_id == repository.id).order_by(Issue.number)
        ).all()
        version_rows = session.scalars(
            select(IssueTextVersion)
            .join(Issue, Issue.id == IssueTextVersion.issue_id)
            .where(Issue.repository_id == repository.id)
            .order_by(
                Issue.number,
                IssueTextVersion.field,
                IssueTextVersion.valid_from,
                IssueTextVersion.sequence,
            )
        ).all()

    versions_by_issue: defaultdict[int, defaultdict[str, list[TextState]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for version in version_rows:
        versions_by_issue[version.issue_id][version.field].append(
            TextState(
                valid_from=version.valid_from,
                sequence=version.sequence,
                text=version.text,
                is_gap=version.is_gap,
            )
        )
    records = tuple(
        IssueRecord(
            number=issue.number,
            created_at=issue.created_at,
            current_title=issue.title,
            current_body=issue.body,
            title_versions=tuple(versions_by_issue[issue.id]["title"]),
            body_versions=tuple(versions_by_issue[issue.id]["body"]),
            last_edited_at=issue.last_edited_at,
        )
        for issue in issue_rows
    )
    if history_rule == "legacy":
        return RepositoryCorpus(slug=slug, issues=records)
    if history_rule != "r6":
        raise ValueError(f"unknown history rule: {history_rule}")
    records, report = apply_r6_history(records, slug, reference_confirmations or {})
    return RepositoryCorpus(slug=slug, issues=records, history_report=report)


def apply_r6_history(
    records: Sequence[IssueRecord],
    repository: str,
    confirmations: Mapping[str, str],
) -> tuple[tuple[IssueRecord, ...], dict[str, object]]:
    """Apply the missing-history rule and classify unrecorded body changes."""

    categories: Counter[str] = Counter()
    applied: Counter[str] = Counter()
    differences = 0
    affected_fields = 0
    cap_fields = 0
    updated: list[IssueRecord] = []
    for issue in records:
        holes = list(issue.history_holes)
        bodies = issue.body_versions
        if len(bodies) == 100 and len(bodies) >= 2:
            holes.append(("body", bodies[0].valid_from, bodies[1].valid_from))
            cap_fields += 1
        if bodies:
            last = bodies[-1]
            current = issue.current_body or ""
            if not last.is_gap and (last.text or "") != current:
                differences += 1
                no_later_edit = (
                    issue.last_edited_at is None and len(bodies) == 1
                ) or issue.last_edited_at == last.valid_from
                if not no_later_edit:
                    category = "unexplained"
                else:
                    category, _moved = classify_unrecorded_change(
                        last.text or "", current, repository, confirmations
                    )
                categories[category] += 1
                if category == "unexplained":
                    holes.append(("body", last.valid_from, None))
                else:
                    applied[category] += 1
        if holes:
            affected_fields += len({hole[0] + ":" + str(issue.number) for hole in holes})
        updated.append(replace(issue, history_holes=tuple(holes)))
    report: dict[str, object] = {
        "rule": "r6-2026-12-25",
        "differences": differences,
        "categories_by_repository": {repository: dict(sorted(categories.items()))},
        "applications_by_repository": {repository: dict(sorted(applied.items()))},
        "affected_fields": affected_fields,
        "limit_100_fields": cap_fields,
    }
    return tuple(updated), report
