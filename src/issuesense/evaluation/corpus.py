"""In-memory text states loaded from the frozen database for evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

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

    def creation_state(self, field: str) -> TextState | None:
        versions = self.title_versions if field == "title" else self.body_versions
        at_creation = [version for version in versions if version.valid_from == self.created_at]
        if not at_creation:
            return None
        return min(at_creation, key=lambda version: version.sequence)

    def state_before(self, field: str, moment: datetime) -> TextState | None:
        versions = self.title_versions if field == "title" else self.body_versions
        applicable = [version for version in versions if version.valid_from < moment]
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

    @property
    def by_number(self) -> dict[int, IssueRecord]:
        return {issue.number: issue for issue in self.issues}


def load_corpus(engine: Engine, slug: str) -> RepositoryCorpus:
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
        )
        for issue in issue_rows
    )
    return RepositoryCorpus(slug=slug, issues=records)
