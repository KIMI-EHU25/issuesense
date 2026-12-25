"""Shared contract v1: the only types that retrieval, evidence, API and UI may exchange.

The contract v1 is frozen. Do not change this file in a feature branch without a
contract change.
A change needs a new contract version and a new ``docs/contracts/v1.schema.json``.

Rules that the types cannot express:

* An issue is identified by its GitHub node ID. Repository and number are for display.
* Rank starts at 1. Scores of different retrievers cannot be compared and are never shown.
* Lifecycle, relationship, evidence and resolution label are separate facts.
  A closed issue is not a fixed issue. A merged pull request is not proof of a fix.
* Missing data is always stated (``availability``, ``truncated``), never left out silently.
* An author role is what GitHub listed when the data was fetched. It is not proof
  of current maintainer authority.
* No user names, no confidence percentages, no issue text in errors or logs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import models_json_schema

from issuesense.errors import IssueSenseError

CONTRACT_VERSION = "1.0"
API_VERSION = "v1"
MAX_QUERY_CHARACTERS = 20_000
MAX_LIMIT = 50
MAX_EXCERPT_CHARACTERS = 400
SLUG_PATTERN = r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"


class ContractModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- identity -----------------------------------------------------------------


class IssueRef(ContractModel):
    node_id: str = Field(min_length=1)
    repository: str = Field(pattern=SLUG_PATTERN)
    number: int = Field(ge=1)


class IssueState(StrEnum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class IssueSummary(ContractModel):
    ref: IssueRef
    title: str
    state: IssueState
    state_reason: str | None = None
    labels: tuple[str, ...] = ()
    created_at: datetime
    closed_at: datetime | None = None
    url: str


class IssueDetail(ContractModel):
    summary: IssueSummary
    body: str | None = None
    body_truncated: bool = False


class RepositorySummary(ContractModel):
    slug: str = Field(pattern=SLUG_PATTERN)
    issue_count: int = Field(ge=0)
    last_synced_at: datetime | None = None


# --- retrieval ----------------------------------------------------------------


class RetrieverName(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class IndexStatus(StrEnum):
    READY = "ready"
    LOADING = "loading"
    MISSING = "missing"
    INCOMPATIBLE = "incompatible"
    MODEL_MISSING = "model_missing"


class IndexReadiness(ContractModel):
    repository: str = Field(pattern=SLUG_PATTERN)
    retriever: RetrieverName
    status: IndexStatus
    index_id: str | None = None
    issue_count: int | None = Field(default=None, ge=0)


class RankedIssue(ContractModel):
    issue: IssueRef
    rank: int = Field(ge=1)
    retriever: RetrieverName


class RetrievalResult(ContractModel):
    items: tuple[RankedIssue, ...] = ()
    index_id: str
    query_truncated: bool = False


# --- evidence -----------------------------------------------------------------


class EvidenceAvailability(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    NOT_FETCHED = "not_fetched"


class EvidenceCategory(StrEnum):
    PULL_REQUEST = "pull_request"
    COMMENT = "comment"
    DUPLICATE = "duplicate"


class PullRequestRelation(StrEnum):
    CLOSING = "closing"
    MENTIONED = "mentioned"


class PullRequestState(StrEnum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    MERGED = "MERGED"


class CommentKind(StrEnum):
    WORKAROUND = "workaround"
    EXPLANATION = "explanation"
    DECLINED = "declined"
    FIX_REFERENCE = "fix_reference"
    UNCLASSIFIED = "unclassified"


class AuthorRole(StrEnum):
    OWNER = "owner"
    MEMBER = "member"
    COLLABORATOR = "collaborator"
    CONTRIBUTOR = "contributor"
    OTHER = "other"
    BOT = "bot"
    UNKNOWN = "unknown"


class ResolutionLabel(StrEnum):
    CLOSED_BY_MERGED_PR = "closed_by_merged_pr"
    RELATED_MERGED_PR = "related_merged_pr"
    FIX_REPORTED_BY_TEAM = "fix_reported_by_team"
    DOCUMENTED_WORKAROUND = "documented_workaround"
    DOCUMENTED_EXPLANATION = "documented_explanation"
    DECLINED = "declined"
    DUPLICATE = "duplicate"
    REOPENED = "reopened"
    CLOSED_WITHOUT_VERIFIED_FIX = "closed_without_verified_fix"
    OPEN_WITHOUT_EVIDENCE = "open_without_evidence"
    NOT_CHECKED = "not_checked"


LABEL_TEXT: Mapping[ResolutionLabel, str] = {
    ResolutionLabel.CLOSED_BY_MERGED_PR: "Closed by merged PR",
    ResolutionLabel.RELATED_MERGED_PR: "Related merged PR",
    ResolutionLabel.FIX_REPORTED_BY_TEAM: "Project team points to a merged PR",
    ResolutionLabel.DOCUMENTED_WORKAROUND: "Documented workaround",
    ResolutionLabel.DOCUMENTED_EXPLANATION: "Documented explanation",
    ResolutionLabel.DECLINED: "Declined, with a reason",
    ResolutionLabel.DUPLICATE: "Duplicate of another issue",
    ResolutionLabel.REOPENED: "Reopened after closing",
    ResolutionLabel.CLOSED_WITHOUT_VERIFIED_FIX: "Closed without verified fix",
    ResolutionLabel.OPEN_WITHOUT_EVIDENCE: "Open, no resolution evidence found",
    ResolutionLabel.NOT_CHECKED: "Evidence not checked",
}


class ChangedFileRef(ContractModel):
    path: str
    change_type: str
    additions: int = Field(ge=0)
    deletions: int = Field(ge=0)


class PullRequestEvidence(ContractModel):
    node_id: str
    repository: str = Field(pattern=SLUG_PATTERN)
    number: int = Field(ge=1)
    title: str
    state: PullRequestState
    merged_at: datetime | None = None
    relation: PullRequestRelation
    same_repository: bool
    changed_files: tuple[ChangedFileRef, ...] = ()
    changed_files_total: int | None = Field(default=None, ge=0)


class CommentEvidence(ContractModel):
    node_id: str
    kind: CommentKind
    author_role: AuthorRole
    is_issue_author: bool
    created_at: datetime
    excerpt: str = Field(max_length=MAX_EXCERPT_CHARACTERS)
    excerpt_truncated: bool = False
    referenced_pull_requests: tuple[str, ...] = ()


class DuplicateEvidence(ContractModel):
    repository: str | None = None
    number: int | None = Field(default=None, ge=1)


class EvidenceItem(ContractModel):
    """One claim with one source. Exactly one of the three detail fields is set."""

    category: EvidenceCategory
    source_url: str
    pull_request: PullRequestEvidence | None = None
    comment: CommentEvidence | None = None
    duplicate: DuplicateEvidence | None = None

    def model_post_init(self, context: Any, /) -> None:
        details = {
            EvidenceCategory.PULL_REQUEST: self.pull_request,
            EvidenceCategory.COMMENT: self.comment,
            EvidenceCategory.DUPLICATE: self.duplicate,
        }
        present = {category for category, value in details.items() if value is not None}
        if present != {self.category}:
            raise ValueError("an evidence item needs exactly the detail of its category")


class IssueEvidence(ContractModel):
    issue_node_id: str
    availability: EvidenceAvailability
    labels: tuple[ResolutionLabel, ...] = Field(min_length=1)
    items: tuple[EvidenceItem, ...] = ()
    items_total: int = Field(default=0, ge=0)
    truncated: bool = False
    fetched_at: datetime | None = None
    rules_version: str


# --- search -------------------------------------------------------------------


class SearchRequest(ContractModel):
    repository: str = Field(pattern=SLUG_PATTERN)
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARACTERS)
    limit: int = Field(default=10, ge=1, le=MAX_LIMIT)
    retriever: RetrieverName | None = None


class RetrieverUse(ContractModel):
    requested: RetrieverName | None = None
    used: RetrieverName
    index_id: str
    fallback_reason: IndexStatus | None = None


class SearchTiming(ContractModel):
    total_ms: float = Field(ge=0)
    retrieval_ms: float = Field(ge=0)
    evidence_ms: float = Field(ge=0)


class SearchResult(ContractModel):
    rank: int = Field(ge=1)
    issue: IssueSummary
    evidence: IssueEvidence


class SearchResponse(ContractModel):
    api_version: str = API_VERSION
    repository: str = Field(pattern=SLUG_PATTERN)
    results: tuple[SearchResult, ...] = ()
    retriever: RetrieverUse
    query_truncated: bool = False
    evidence_available: bool = True
    timing: SearchTiming
    is_fixture: bool = False


# --- errors and readiness -----------------------------------------------------


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    EMPTY_QUERY = "empty_query"
    QUERY_TOO_LONG = "query_too_long"
    REPOSITORY_NOT_FOUND = "repository_not_found"
    ISSUE_NOT_FOUND = "issue_not_found"
    INDEX_MISSING = "index_missing"
    INDEX_INCOMPATIBLE = "index_incompatible"
    INDEX_LOADING = "index_loading"
    MODEL_MISSING = "model_missing"
    DATABASE_UNAVAILABLE = "database_unavailable"
    INTERNAL_ERROR = "internal_error"


class ErrorDetail(ContractModel):
    code: ErrorCode
    message: str
    request_id: str


class ErrorResponse(ContractModel):
    api_version: str = API_VERSION
    error: ErrorDetail


class ReadinessResponse(ContractModel):
    api_version: str = API_VERSION
    ready: bool
    database: bool
    indexes: tuple[IndexReadiness, ...] = ()


class RetrieverUnavailableError(IssueSenseError):
    """The requested retriever cannot answer now. Carries only the readiness state."""

    def __init__(self, readiness: IndexReadiness) -> None:
        self.readiness = readiness
        super().__init__(f"Retriever {readiness.retriever} is {readiness.status}")


# --- interfaces ---------------------------------------------------------------


class Retriever(Protocol):
    """Ranks stored issues of one repository. Must not read evidence."""

    @property
    def name(self) -> RetrieverName: ...

    def readiness(self, repository: str) -> IndexReadiness: ...

    def search(self, repository: str, query: str, *, limit: int) -> RetrievalResult:
        """Return at most ``limit`` issues, or raise ``RetrieverUnavailableError``."""
        ...


class EvidenceProvider(Protocol):
    """Reads stored evidence. Must not call GitHub and must not change the ranking."""

    def get_many(self, issue_node_ids: Sequence[str]) -> Mapping[str, IssueEvidence]:
        """Return one entry for every requested ID, also when nothing was fetched."""
        ...


class IssueRepository(Protocol):
    def repositories(self) -> tuple[RepositorySummary, ...]: ...

    def get_many(self, node_ids: Sequence[str]) -> Mapping[str, IssueSummary]: ...

    def get(self, repository: str, number: int) -> IssueDetail | None: ...


class SearchService(Protocol):
    def search(self, request: SearchRequest) -> SearchResponse: ...


PUBLIC_MODELS: tuple[type[ContractModel], ...] = (
    SearchRequest,
    SearchResponse,
    IssueDetail,
    IssueEvidence,
    RepositorySummary,
    ReadinessResponse,
    ErrorResponse,
    RetrievalResult,
)


def contract_schema() -> dict[str, Any]:
    _, schema = models_json_schema(
        [(model, "serialization") for model in PUBLIC_MODELS],
        title=f"IssueSense contract {CONTRACT_VERSION}",
    )
    return schema
