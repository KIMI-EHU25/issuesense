"""Database-only evidence provider for contract v1."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.contracts import (
    AuthorRole,
    ChangedFileRef,
    CommentEvidence,
    CommentKind,
    DuplicateEvidence,
    EvidenceAvailability,
    EvidenceCategory,
    EvidenceItem,
    IssueEvidence,
    PullRequestEvidence,
    PullRequestRelation,
    PullRequestState,
    ResolutionLabel,
)
from issuesense.evidence.rules import (
    RULES_VERSION,
    CommentAssessment,
    assess_comment,
    author_role_from,
    clean_comment_text,
    is_team_role,
    switched_comment_kind,
)
from issuesense.models import (
    ChangedFile,
    DuplicateLink,
    Issue,
    IssueComment,
    IssueEvidenceState,
    IssuePullRequestLink,
    PullRequest,
    Repository,
)

MAX_ITEMS = 8
MAX_NEUTRAL_COMMENTS = 3
MIN_NEUTRAL_COMMENT_CHARACTERS = 20
DEFAULT_AUDITED_REPOSITORIES = ("astral-sh/uv",)

# Lower is stronger.  The order is a presentation choice, not a confidence
# score: no number is shown to a caller.
_PRIORITY_CLOSED_BY_MERGED = 0
_PRIORITY_FIX_REFERENCE = 1
_PRIORITY_RELATED_MERGED = 2
_PRIORITY_MENTIONED_MERGED = 3
_PRIORITY_WORKAROUND = 4
_PRIORITY_EXPLANATION = 5
_PRIORITY_DECLINED = 6
_PRIORITY_DUPLICATE = 7
_PRIORITY_OTHER_PULL_REQUEST = 8
_PRIORITY_UNCLASSIFIED = 9
_PRIORITY_NEUTRAL_TEAM_COMMENT = 10

_ACTUAL_CLOSING_SOURCES = frozenset({"closing_reference", "closed_event", "closed_event_commit"})
_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_GREETING_PREFIX = re.compile(
    r"(?i)\A\s*(?:(?:hi|hello|hey|thank\s+you|thanks|cheers|greetings)\b[\s,!.:;()\-]*)+"
)


@dataclass(frozen=True)
class _IssueData:
    issue_id: int
    node_id: str
    number: int
    state: str
    state_reason: str | None
    url: str
    repository: str
    state_row: IssueEvidenceState | None


@dataclass(frozen=True)
class _CommentAssessment:
    row: IssueComment
    role: AuthorRole
    assessment: CommentAssessment | None


class StoredEvidenceProvider:
    """Read one IssueEvidence for every requested node ID from the database."""

    def __init__(
        self,
        engine: Engine,
        *,
        audited_repositories: Collection[str] = DEFAULT_AUDITED_REPOSITORIES,
    ) -> None:
        self._engine = engine
        self._audited_repositories = frozenset(
            repository.lower() for repository in audited_repositories
        )

    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, IssueEvidence]:
        requested = list(dict.fromkeys(issue_node_ids))
        if not requested:
            return {}
        with Session(self._engine) as session:
            issues = self._load_issues(session, requested)
            by_id = {issue.node_id: issue for issue in issues}
            issue_ids = [issue.issue_id for issue in issues]
            duplicates_by_issue: dict[int, list[DuplicateLink]] = defaultdict(list)
            links_by_issue: dict[int, list[tuple[IssuePullRequestLink, PullRequest]]] = defaultdict(
                list
            )
            comments_by_issue: dict[int, list[IssueComment]] = defaultdict(list)
            changed_by_pull_request: dict[int, list[ChangedFile]] = defaultdict(list)
            if issue_ids:
                for row in session.scalars(
                    select(DuplicateLink).where(
                        DuplicateLink.duplicate_issue_id.in_(issue_ids),
                        DuplicateLink.is_current.is_(True),
                    )
                ):
                    duplicates_by_issue[row.duplicate_issue_id].append(row)
                for link, pull_request in session.execute(
                    select(IssuePullRequestLink, PullRequest)
                    .join(
                        PullRequest,
                        PullRequest.id == IssuePullRequestLink.pull_request_id,
                    )
                    .where(IssuePullRequestLink.issue_id.in_(issue_ids))
                ):
                    links_by_issue[link.issue_id].append((link, pull_request))
                for comment in session.scalars(
                    select(IssueComment).where(IssueComment.issue_id.in_(issue_ids))
                ):
                    comments_by_issue[comment.issue_id].append(comment)
                pull_request_ids = sorted(
                    {
                        pull_request.id
                        for rows in links_by_issue.values()
                        for _, pull_request in rows
                    }
                )
                if pull_request_ids:
                    for changed_file in session.scalars(
                        select(ChangedFile)
                        .where(ChangedFile.pull_request_id.in_(pull_request_ids))
                        .order_by(ChangedFile.id)
                    ):
                        changed_by_pull_request[changed_file.pull_request_id].append(changed_file)
            result: dict[str, IssueEvidence] = {}
            for node_id in requested:
                issue = by_id.get(node_id)
                if issue is None:
                    result[node_id] = _empty_not_fetched(node_id)
                    continue
                if issue.repository.lower() not in self._audited_repositories:
                    result[node_id] = _empty_not_fetched(node_id)
                    continue
                result[node_id] = self._build_evidence(
                    issue,
                    duplicates_by_issue.get(issue.issue_id, []),
                    links_by_issue.get(issue.issue_id, []),
                    comments_by_issue.get(issue.issue_id, []),
                    changed_by_pull_request,
                )
            return result

    def _load_issues(self, session: Session, requested: list[str]) -> list[_IssueData]:
        rows = session.execute(
            select(
                Issue.id,
                Issue.node_id,
                Issue.number,
                Issue.state,
                Issue.state_reason,
                Issue.url,
                Repository.owner,
                Repository.name,
            )
            .join(Repository, Repository.id == Issue.repository_id)
            .where(Issue.node_id.in_(requested))
        ).all()
        issue_ids = [int(row[0]) for row in rows]
        states: dict[int, IssueEvidenceState] = {}
        if issue_ids:
            states = {
                row.issue_id: row
                for row in session.scalars(
                    select(IssueEvidenceState).where(IssueEvidenceState.issue_id.in_(issue_ids))
                )
            }
        return [
            _IssueData(
                issue_id=int(row[0]),
                node_id=row[1],
                number=int(row[2]),
                state=row[3],
                state_reason=row[4],
                url=row[5],
                repository=f"{row[6]}/{row[7]}",
                state_row=states.get(int(row[0])),
            )
            for row in rows
        ]

    def _build_evidence(
        self,
        issue: _IssueData,
        duplicate_links: Sequence[DuplicateLink],
        link_rows: Sequence[tuple[IssuePullRequestLink, PullRequest]],
        comment_rows: Sequence[IssueComment],
        changed_by_pull_request: Mapping[int, list[ChangedFile]],
    ) -> IssueEvidence:
        state = issue.state_row
        if state is None:
            return _empty_not_fetched(issue.node_id)
        if state.status == "failed":
            return IssueEvidence(
                issue_node_id=issue.node_id,
                availability=EvidenceAvailability.FAILED,
                labels=(ResolutionLabel.NOT_CHECKED,),
                items=(),
                items_total=0,
                truncated=False,
                fetched_at=state.fetched_at,
                rules_version=RULES_VERSION,
            )
        availability = (
            EvidenceAvailability.COMPLETE
            if state.status == "complete"
            else EvidenceAvailability.INCOMPLETE
        )

        pull_request_rows: dict[str, PullRequest] = {}
        pull_request_relations: dict[str, set[str]] = defaultdict(set)
        pull_request_sources: dict[str, set[str]] = defaultdict(set)
        links_by_pull_request: dict[str, list[IssuePullRequestLink]] = defaultdict(list)
        for link, pull_request in link_rows:
            pull_request_rows[pull_request.node_id] = pull_request
            pull_request_relations[pull_request.node_id].add(link.relation)
            pull_request_sources[pull_request.node_id].add(link.source)
            links_by_pull_request[pull_request.node_id].append(link)
        changed_files = changed_by_pull_request

        comment_pull_requests: dict[str, list[PullRequest]] = defaultdict(list)
        for link, pull_request in link_rows:
            if link.source == "comment_text":
                comment_pull_requests[link.source_key].append(pull_request)

        comment_assessments: list[_CommentAssessment] = []
        issue_closed_at = state.last_closed_at
        for comment in sorted(comment_rows, key=lambda row: (row.created_at, row.node_id)):
            if comment.author_kind == "bot" or comment.is_minimized:
                continue
            role = author_role_from(comment.author_association, comment.author_kind)
            merged_comment_references = {
                (pull_request.repository_full_name.lower(), pull_request.number)
                for pull_request in comment_pull_requests.get(comment.node_id, [])
                if pull_request.state == "MERGED"
            }
            assessment = assess_comment(
                comment.body,
                role=role,
                issue_state=issue.state,
                issue_state_reason=issue.state_reason,
                default_repository=issue.repository,
                merged_pull_requests=merged_comment_references,
                comment_created_at=comment.created_at,
                issue_closed_at=issue_closed_at,
            )
            comment_assessments.append(
                _CommentAssessment(row=comment, role=role, assessment=assessment)
            )

        reopened = state.last_reopened_at is not None or issue.state_reason == "REOPENED"
        duplicate = bool(duplicate_links) or issue.state_reason == "DUPLICATE"
        closing_merged: list[PullRequest] = []
        mentioned_only_merged: list[PullRequest] = []
        for node_id, pull_request in pull_request_rows.items():
            relations = pull_request_relations[node_id]
            sources = pull_request_sources[node_id]
            is_actual_closing = "closing" in relations and bool(sources & _ACTUAL_CLOSING_SOURCES)
            same_repository = pull_request.repository_full_name.lower() == issue.repository.lower()
            if pull_request.state == "MERGED":
                if is_actual_closing:
                    closing_merged.append(pull_request)
                elif "mentioned" in relations and same_repository:
                    mentioned_only_merged.append(pull_request)

        reopened_at = state.last_reopened_at
        qualifying_closing: list[PullRequest] = []
        for pull_request in closing_merged:
            if pull_request.merged_at is None:
                continue
            if reopened_at is not None and pull_request.merged_at <= reopened_at:
                continue
            last_event_names_it = state.last_closed_at is not None and any(
                link.source in {"closed_event", "closed_event_commit"}
                and link.linked_at == state.last_closed_at
                for link in links_by_pull_request.get(pull_request.node_id, [])
            )
            if last_event_names_it:
                qualifying_closing.append(pull_request)
        closed_by_candidate = bool(issue.state == "CLOSED" and qualifying_closing)

        fix_comments = [
            item
            for item in comment_assessments
            if item.assessment is not None
            and switched_comment_kind(item.assessment.kind) == CommentKind.FIX_REFERENCE
        ]
        problem_remain_comments = [
            item
            for item in comment_assessments
            if item.assessment is not None
            and item.assessment.problem_remains
            and is_team_role(item.role)
        ]
        fix_times = [item.row.created_at for item in fix_comments]
        fix_times.extend(
            pull_request.merged_at
            for pull_request in qualifying_closing
            if pull_request.merged_at is not None
        )
        latest_fix_time: datetime | None = max(fix_times) if fix_times else None
        contradicted = False
        if latest_fix_time is not None:
            if reopened_at is not None and reopened_at > latest_fix_time:
                contradicted = True
            if any(item.row.created_at > latest_fix_time for item in problem_remain_comments):
                contradicted = True
            if any(
                item.assessment is not None and item.assessment.problem_remains
                for item in fix_comments
            ):
                contradicted = True

        closed_by_merged_pr = closed_by_candidate and not contradicted
        qualifying_closing_ids = {pull_request.node_id for pull_request in qualifying_closing}
        related_merged_pr = bool(
            mentioned_only_merged
            or (closing_merged and not closed_by_merged_pr)
            or any(
                pull_request.node_id not in qualifying_closing_ids
                for pull_request in closing_merged
            )
        )
        fix_reported = bool(fix_comments) and not contradicted
        workaround = any(
            item.assessment is not None
            and switched_comment_kind(item.assessment.kind) == CommentKind.WORKAROUND
            for item in comment_assessments
        )
        explanation = any(
            item.assessment is not None
            and switched_comment_kind(item.assessment.kind) == CommentKind.EXPLANATION
            for item in comment_assessments
        )
        declined = any(
            item.assessment is not None
            and switched_comment_kind(item.assessment.kind) == CommentKind.DECLINED
            for item in comment_assessments
        )
        closed_without_verified_fix = (
            issue.state == "CLOSED"
            and not duplicate
            and not declined
            and not closed_by_merged_pr
            and not fix_reported
        )
        evidence_labels = {
            ResolutionLabel.RELATED_MERGED_PR,
            ResolutionLabel.FIX_REPORTED_BY_TEAM,
            ResolutionLabel.DOCUMENTED_WORKAROUND,
            ResolutionLabel.DOCUMENTED_EXPLANATION,
            ResolutionLabel.DECLINED,
            ResolutionLabel.DUPLICATE,
            ResolutionLabel.REOPENED,
        }
        present: set[ResolutionLabel] = set()
        if closed_by_merged_pr:
            present.add(ResolutionLabel.CLOSED_BY_MERGED_PR)
        if related_merged_pr:
            present.add(ResolutionLabel.RELATED_MERGED_PR)
        if fix_reported:
            present.add(ResolutionLabel.FIX_REPORTED_BY_TEAM)
        if workaround:
            present.add(ResolutionLabel.DOCUMENTED_WORKAROUND)
        if explanation:
            present.add(ResolutionLabel.DOCUMENTED_EXPLANATION)
        if declined:
            present.add(ResolutionLabel.DECLINED)
        if duplicate:
            present.add(ResolutionLabel.DUPLICATE)
        if reopened:
            present.add(ResolutionLabel.REOPENED)
        if closed_without_verified_fix:
            present.add(ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX)
        if issue.state == "OPEN" and not (present & evidence_labels):
            present.add(ResolutionLabel.OPEN_WITHOUT_EVIDENCE)
        labels = tuple(label for label in ResolutionLabel if label in present)

        closing_candidate_ids = qualifying_closing_ids
        items: list[tuple[int, datetime, EvidenceItem]] = []
        for node_id, pull_request in pull_request_rows.items():
            relation = (
                PullRequestRelation.CLOSING
                if "closing" in pull_request_relations[node_id]
                else PullRequestRelation.MENTIONED
            )
            is_actual_closing = "closing" in pull_request_relations[node_id] and bool(
                pull_request_sources[node_id] & _ACTUAL_CLOSING_SOURCES
            )
            same_repository = pull_request.repository_full_name.lower() == issue.repository.lower()
            # A PR of another repository that only mentions the issue is kept in
            # the database for provenance, but it is not evidence shown here.
            if not same_repository and not is_actual_closing:
                continue
            if relation is PullRequestRelation.CLOSING:
                file_refs = tuple(
                    ChangedFileRef(
                        path=row.path,
                        change_type=row.change_type,
                        additions=row.additions,
                        deletions=row.deletions,
                    )
                    for row in changed_files.get(pull_request.id, [])
                )
                changed_files_total = pull_request.changed_file_count
            else:
                file_refs = ()
                changed_files_total = None
            pull_request_evidence = PullRequestEvidence(
                node_id=node_id,
                repository=pull_request.repository_full_name,
                number=pull_request.number,
                title=pull_request.title,
                state=PullRequestState(pull_request.state),
                merged_at=pull_request.merged_at,
                relation=relation,
                same_repository=same_repository,
                changed_files=file_refs,
                changed_files_total=changed_files_total,
            )
            if not _github_url(pull_request.url):
                continue
            if closed_by_merged_pr and is_actual_closing and node_id in closing_candidate_ids:
                priority = _PRIORITY_CLOSED_BY_MERGED
            elif pull_request.state == "MERGED" and is_actual_closing:
                priority = _PRIORITY_RELATED_MERGED
            elif pull_request.state == "MERGED" and "mentioned" in pull_request_relations[node_id]:
                priority = _PRIORITY_MENTIONED_MERGED
            else:
                priority = _PRIORITY_OTHER_PULL_REQUEST
            source_url = pull_request.url
            timestamp = pull_request.merged_at or pull_request.closed_at or pull_request.created_at
            items.append(
                (
                    priority,
                    timestamp,
                    EvidenceItem(
                        category=EvidenceCategory.PULL_REQUEST,
                        source_url=source_url,
                        pull_request=pull_request_evidence,
                    ),
                )
            )

        classified = [
            item
            for item in comment_assessments
            if item.assessment is not None
            and switched_comment_kind(item.assessment.kind) != CommentKind.UNCLASSIFIED
        ]
        unclassified_team = [
            item
            for item in comment_assessments
            if item.assessment is not None
            and switched_comment_kind(item.assessment.kind) == CommentKind.UNCLASSIFIED
            and is_team_role(item.role)
        ]
        unclassified_to_show: list[_CommentAssessment] = []
        neutral_priorities: dict[int, int] = {}
        neutral_mode = not classified
        if neutral_mode:
            signal: list[_CommentAssessment] = []
            fallback: list[_CommentAssessment] = []
            for item in comment_assessments:
                assessment = item.assessment
                if assessment is None:
                    continue
                if assessment.kind is not CommentKind.UNCLASSIFIED or assessment.problem_remains:
                    signal.append(item)
                elif is_team_role(item.role) and _comment_has_substance(item.row.body):
                    fallback.append(item)
            signal.sort(
                key=lambda item: (item.row.created_at, item.row.node_id),
                reverse=True,
            )
            fallback.sort(
                key=lambda item: (item.row.created_at, item.row.node_id),
                reverse=True,
            )
            unclassified_to_show = signal[:MAX_NEUTRAL_COMMENTS]
            for item in unclassified_to_show:
                neutral_priorities[id(item)] = _PRIORITY_UNCLASSIFIED
            for item in fallback:
                if len(unclassified_to_show) >= MAX_NEUTRAL_COMMENTS:
                    break
                unclassified_to_show.append(item)
                neutral_priorities[id(item)] = _PRIORITY_NEUTRAL_TEAM_COMMENT
        else:
            contradictions = [
                item
                for item in unclassified_team
                if item.assessment is not None and item.assessment.problem_remains
            ]
            unclassified_to_show = contradictions[-2:]
            switched_off_comments = [
                item
                for item in comment_assessments
                if item.assessment is not None
                and item.assessment.kind is not CommentKind.UNCLASSIFIED
                and switched_comment_kind(item.assessment.kind) is CommentKind.UNCLASSIFIED
                and item not in unclassified_to_show
            ]
            unclassified_to_show.extend(switched_off_comments)
        for item in comment_assessments:
            assessment = item.assessment
            if assessment is None:
                continue
            kind = switched_comment_kind(assessment.kind)
            show = kind != CommentKind.UNCLASSIFIED or item in unclassified_to_show
            if not show:
                continue
            if not _github_url(item.row.url):
                continue
            merged_node_ids = tuple(
                sorted(
                    {
                        pull_request.node_id
                        for pull_request in comment_pull_requests.get(item.row.node_id, [])
                        if pull_request.state == "MERGED"
                    }
                )
            )
            referenced = merged_node_ids if kind == CommentKind.FIX_REFERENCE else ()
            comment_evidence = CommentEvidence(
                node_id=item.row.node_id,
                kind=kind,
                author_role=item.role,
                is_issue_author=item.row.is_issue_author,
                created_at=item.row.created_at,
                excerpt=assessment.excerpt[:400],
                excerpt_truncated=assessment.excerpt_truncated,
                referenced_pull_requests=referenced,
            )
            if neutral_mode:
                priority = neutral_priorities.get(id(item), _PRIORITY_UNCLASSIFIED)
            elif kind == CommentKind.FIX_REFERENCE:
                priority = _PRIORITY_FIX_REFERENCE
            elif kind == CommentKind.WORKAROUND:
                priority = _PRIORITY_WORKAROUND
            elif kind == CommentKind.EXPLANATION:
                priority = _PRIORITY_EXPLANATION
            elif kind == CommentKind.DECLINED:
                priority = _PRIORITY_DECLINED
            else:
                priority = _PRIORITY_UNCLASSIFIED
            items.append(
                (
                    priority,
                    item.row.created_at,
                    EvidenceItem(
                        category=EvidenceCategory.COMMENT,
                        source_url=item.row.url,
                        comment=comment_evidence,
                    ),
                )
            )

        if duplicate:
            duplicate_evidence = _duplicate_evidence(duplicate_links)
            duplicate_url = issue.url if _github_url(issue.url) else None
            if duplicate_url is not None:
                items.append(
                    (
                        _PRIORITY_DUPLICATE,
                        state.fetched_at,
                        EvidenceItem(
                            category=EvidenceCategory.DUPLICATE,
                            source_url=duplicate_url,
                            duplicate=duplicate_evidence,
                        ),
                    )
                )

        items.sort(key=lambda entry: (entry[0], _negated_timestamp(entry[1]), entry[2].source_url))
        ordered = [entry[2] for entry in items]
        total = len(ordered)
        truncated = total > MAX_ITEMS
        return IssueEvidence(
            issue_node_id=issue.node_id,
            availability=availability,
            labels=labels,
            items=tuple(ordered[:MAX_ITEMS]),
            items_total=total,
            truncated=truncated,
            fetched_at=state.fetched_at,
            rules_version=RULES_VERSION,
        )


def _empty_not_fetched(node_id: str) -> IssueEvidence:
    return IssueEvidence(
        issue_node_id=node_id,
        availability=EvidenceAvailability.NOT_FETCHED,
        labels=(ResolutionLabel.NOT_CHECKED,),
        items=(),
        items_total=0,
        truncated=False,
        fetched_at=None,
        rules_version=RULES_VERSION,
    )


def _duplicate_evidence(duplicate_links: Sequence[DuplicateLink]) -> DuplicateEvidence:
    if not duplicate_links:
        return DuplicateEvidence()
    link = duplicate_links[0]
    return DuplicateEvidence(
        repository=link.canonical_repository,
        number=link.canonical_number,
    )


def _github_url(value: str) -> bool:
    return value.startswith("https://github.com/")


def _comment_has_substance(body: str) -> bool:
    """A deliberately simple neutrality filter for fallback team comments.

    Links and code are useful even when short.  Otherwise require at least 20
    alphanumeric characters after removing a leading greeting; this drops
    replies such as "Thanks for following up!" without interpreting meaning.
    """

    text = clean_comment_text(body)
    if _URL.search(text) or "[code block]" in text:
        return True
    text = _GREETING_PREFIX.sub("", text)
    return len(re.sub(r"[^A-Za-z0-9]+", "", text)) >= MIN_NEUTRAL_COMMENT_CHARACTERS


def _negated_timestamp(value: datetime) -> float:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return -value.timestamp()
