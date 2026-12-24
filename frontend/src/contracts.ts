/**
 * Generated from docs/contracts/v1.schema.json.
 * Do not edit by hand: run `npm run generate:types` in frontend/.
 * Schema SHA-256: 46382ba92be9b05fffa94b090aa7d373b11c4a307fe024786359cd585ed27ebf
 */

/* eslint-disable */

export type AuthorRole = "owner" | "member" | "collaborator" | "contributor" | "other" | "bot" | "unknown";

export interface ChangedFileRef {
  readonly additions: number;
  readonly change_type: string;
  readonly deletions: number;
  readonly path: string;
}

export interface CommentEvidence {
  readonly author_role: AuthorRole;
  readonly created_at: string;
  readonly excerpt: string;
  readonly excerpt_truncated?: boolean;
  readonly is_issue_author: boolean;
  readonly kind: CommentKind;
  readonly node_id: string;
  readonly referenced_pull_requests?: Array<string>;
}

export type CommentKind = "workaround" | "explanation" | "declined" | "fix_reference" | "unclassified";

export interface DuplicateEvidence {
  readonly number?: number | null;
  readonly repository?: string | null;
}

export type ErrorCode = "invalid_request" | "empty_query" | "query_too_long" | "repository_not_found" | "issue_not_found" | "index_missing" | "index_incompatible" | "index_loading" | "model_missing" | "database_unavailable" | "internal_error";

export interface ErrorDetail {
  readonly code: ErrorCode;
  readonly message: string;
  readonly request_id: string;
}

export interface ErrorResponse {
  readonly api_version?: string;
  readonly error: ErrorDetail;
}

export type EvidenceAvailability = "complete" | "incomplete" | "failed" | "not_fetched";

export type EvidenceCategory = "pull_request" | "comment" | "duplicate";

export interface EvidenceItem {
  readonly category: EvidenceCategory;
  readonly comment?: CommentEvidence | null;
  readonly duplicate?: DuplicateEvidence | null;
  readonly pull_request?: PullRequestEvidence | null;
  readonly source_url: string;
}

export interface IndexReadiness {
  readonly index_id?: string | null;
  readonly issue_count?: number | null;
  readonly repository: string;
  readonly retriever: RetrieverName;
  readonly status: IndexStatus;
}

export type IndexStatus = "ready" | "loading" | "missing" | "incompatible" | "model_missing";

export interface IssueDetail {
  readonly body?: string | null;
  readonly body_truncated?: boolean;
  readonly summary: IssueSummary;
}

export interface IssueEvidence {
  readonly availability: EvidenceAvailability;
  readonly fetched_at?: string | null;
  readonly issue_node_id: string;
  readonly items?: Array<EvidenceItem>;
  readonly items_total?: number;
  readonly labels: Array<ResolutionLabel>;
  readonly rules_version: string;
  readonly truncated?: boolean;
}

export interface IssueRef {
  readonly node_id: string;
  readonly number: number;
  readonly repository: string;
}

export type IssueState = "OPEN" | "CLOSED";

export interface IssueSummary {
  readonly closed_at?: string | null;
  readonly created_at: string;
  readonly labels?: Array<string>;
  readonly ref: IssueRef;
  readonly state: IssueState;
  readonly state_reason?: string | null;
  readonly title: string;
  readonly url: string;
}

export interface PullRequestEvidence {
  readonly changed_files?: Array<ChangedFileRef>;
  readonly changed_files_total?: number | null;
  readonly merged_at?: string | null;
  readonly node_id: string;
  readonly number: number;
  readonly relation: PullRequestRelation;
  readonly repository: string;
  readonly same_repository: boolean;
  readonly state: PullRequestState;
  readonly title: string;
}

export type PullRequestRelation = "closing" | "mentioned";

export type PullRequestState = "OPEN" | "CLOSED" | "MERGED";

export interface RankedIssue {
  readonly issue: IssueRef;
  readonly rank: number;
  readonly retriever: RetrieverName;
}

export interface ReadinessResponse {
  readonly api_version?: string;
  readonly database: boolean;
  readonly indexes?: Array<IndexReadiness>;
  readonly ready: boolean;
}

export interface RepositorySummary {
  readonly issue_count: number;
  readonly last_synced_at?: string | null;
  readonly slug: string;
}

export type ResolutionLabel = "closed_by_merged_pr" | "related_merged_pr" | "fix_reported_by_team" | "documented_workaround" | "documented_explanation" | "declined" | "duplicate" | "reopened" | "closed_without_verified_fix" | "open_without_evidence" | "not_checked";

export interface RetrievalResult {
  readonly index_id: string;
  readonly items?: Array<RankedIssue>;
  readonly query_truncated?: boolean;
}

export type RetrieverName = "bm25" | "dense" | "hybrid";

export interface RetrieverUse {
  readonly fallback_reason?: IndexStatus | null;
  readonly index_id: string;
  readonly requested?: RetrieverName | null;
  readonly used: RetrieverName;
}

export interface SearchRequest {
  readonly limit?: number;
  readonly query: string;
  readonly repository: string;
  readonly retriever?: RetrieverName | null;
}

export interface SearchResponse {
  readonly api_version?: string;
  readonly evidence_available?: boolean;
  readonly is_fixture?: boolean;
  readonly query_truncated?: boolean;
  readonly repository: string;
  readonly results?: Array<SearchResult>;
  readonly retriever: RetrieverUse;
  readonly timing: SearchTiming;
}

export interface SearchResult {
  readonly evidence: IssueEvidence;
  readonly issue: IssueSummary;
  readonly rank: number;
}

export interface SearchTiming {
  readonly evidence_ms: number;
  readonly retrieval_ms: number;
  readonly total_ms: number;
}
