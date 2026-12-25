import type {
  CommentEvidence,
  EvidenceItem,
  IssueEvidence,
  PullRequestEvidence,
  ResolutionLabel,
} from "./contracts";
import labelText from "./labels.json";

const LABEL_TEXT: Record<string, string> = labelText;
const PROJECT_TEAM_ROLES = new Set(["owner", "member", "collaborator"]);

export const BEST_EVIDENCE_ORDER: readonly ResolutionLabel[] = [
  "closed_by_merged_pr",
  "fix_reported_by_team",
  "documented_workaround",
  "documented_explanation",
  "declined",
  "duplicate",
  "related_merged_pr",
];

export function firstWords(text: string, limit = 120): string {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (normalized.length <= limit) {
    return normalized;
  }
  return `${normalized.slice(0, limit).trimEnd()}…`;
}

function commentSource(comment: CommentEvidence): string {
  return commentAuthorPhrase(comment);
}

export function commentAuthorPhrase(comment: CommentEvidence): string {
  if (PROJECT_TEAM_ROLES.has(comment.author_role)) {
    return "the project team";
  }
  if (comment.is_issue_author) {
    return "the issue author";
  }
  return "a GitHub user";
}

function findComment(
  items: readonly EvidenceItem[],
  kind: string,
): CommentEvidence | null {
  for (const item of items) {
    if (item.comment && item.comment.kind === kind) {
      return item.comment;
    }
  }
  return null;
}

export interface LatestComment {
  readonly comment: CommentEvidence;
  readonly sourceUrl: string;
}

function isNewerComment(candidate: CommentEvidence, current: CommentEvidence): boolean {
  const candidateTime = Date.parse(candidate.created_at);
  const currentTime = Date.parse(current.created_at);
  if (candidateTime !== currentTime) {
    return candidateTime > currentTime;
  }
  // Same order as the server: newest first, then the higher node ID.
  return candidate.node_id > current.node_id;
}

/** The newest comment of any kind or role; a date tie is broken by node ID. */
export function latestComment(evidence: IssueEvidence): LatestComment | null {
  let best: LatestComment | null = null;
  for (const item of evidence.items ?? []) {
    if (!item.comment) {
      continue;
    }
    if (best === null || isNewerComment(item.comment, best.comment)) {
      best = { comment: item.comment, sourceUrl: item.source_url };
    }
  }
  return best;
}

const COMMENT_PREVIEW_LIMIT = 120;

/** Beginning of a comment excerpt for the result line; ellipsis means it was cut. */
export function commentPreviewText(comment: CommentEvidence): string {
  const normalized = comment.excerpt.replace(/\s+/g, " ").trim();
  const shortened = normalized.length > COMMENT_PREVIEW_LIMIT;
  const shown = shortened
    ? normalized.slice(0, COMMENT_PREVIEW_LIMIT).trimEnd()
    : normalized;
  if (!shortened && !comment.excerpt_truncated) {
    return shown;
  }
  return shown.endsWith("...") ? shown : `${shown}...`;
}

/** True only when the one-line evidence is just a state, never a PR or duplicate. */
export function isStateOnlyEvidence(evidence: IssueEvidence): boolean {
  const labels = new Set<string>(evidence.labels ?? []);
  for (const label of BEST_EVIDENCE_ORDER) {
    if (labels.has(label)) {
      return false;
    }
  }
  return (
    labels.has("reopened") ||
    labels.has("closed_without_verified_fix") ||
    labels.has("open_without_evidence")
  );
}

function findPullRequest(
  items: readonly EvidenceItem[],
  relation: "closing" | "mentioned" | null,
  state: "MERGED" | null,
): PullRequestEvidence | null {
  for (const item of items) {
    const pullRequest = item.pull_request;
    if (!pullRequest) {
      continue;
    }
    if (relation !== null && pullRequest.relation !== relation) {
      continue;
    }
    if (state !== null && pullRequest.state !== state) {
      continue;
    }
    return pullRequest;
  }
  return null;
}

function lineForLabel(
  label: ResolutionLabel,
  items: readonly EvidenceItem[],
): string | null {
  switch (label) {
    case "closed_by_merged_pr": {
      const pullRequest = findPullRequest(items, "closing", "MERGED");
      if (!pullRequest) {
        return null;
      }
      const repository = pullRequest.same_repository ? "" : `${pullRequest.repository} `;
      return `Closed by PR ${repository}#${pullRequest.number} (merged)`;
    }
    case "fix_reported_by_team": {
      const comment = findComment(items, "fix_reference");
      return comment
        ? `${LABEL_TEXT.fix_reported_by_team}: ${firstWords(comment.excerpt)}`
        : null;
    }
    case "documented_workaround": {
      const comment = findComment(items, "workaround");
      return comment
        ? `Workaround from ${commentSource(comment)}: ${firstWords(comment.excerpt)}`
        : null;
    }
    case "documented_explanation": {
      const comment = findComment(items, "explanation");
      return comment
        ? `Explanation from ${commentSource(comment)}: ${firstWords(comment.excerpt)}`
        : null;
    }
    case "declined": {
      const comment = findComment(items, "declined");
      return comment ? `${LABEL_TEXT.declined}: ${firstWords(comment.excerpt)}` : null;
    }
    case "duplicate": {
      for (const item of items) {
        if (item.duplicate) {
          const { repository, number } = item.duplicate;
          if (repository && number) {
            return `Duplicate of ${repository} #${number}`;
          }
          if (repository) {
            return `Duplicate of ${repository}`;
          }
          if (number) {
            return `Duplicate of issue #${number}`;
          }
          return LABEL_TEXT.duplicate;
        }
      }
      return null;
    }
    case "related_merged_pr": {
      const pullRequest = findPullRequest(items, null, "MERGED");
      if (!pullRequest) {
        return null;
      }
      const repository = pullRequest.same_repository ? "" : `${pullRequest.repository} `;
      return `Related PR ${repository}#${pullRequest.number} (merged)`;
    }
    default:
      return null;
  }
}

export function bestEvidenceLine(evidence: IssueEvidence): string {
  const labels = new Set<string>(evidence.labels ?? []);
  const items = evidence.items ?? [];

  for (const label of BEST_EVIDENCE_ORDER) {
    if (labels.has(label)) {
      return lineForLabel(label, items) ?? LABEL_TEXT[label];
    }
  }

  if (labels.has("reopened")) {
    return LABEL_TEXT.reopened;
  }
  if (labels.has("closed_without_verified_fix")) {
    return LABEL_TEXT.closed_without_verified_fix;
  }
  if (labels.has("open_without_evidence")) {
    return LABEL_TEXT.open_without_evidence;
  }
  if (labels.has("not_checked")) {
    return LABEL_TEXT.not_checked;
  }
  for (const label of labels) {
    if (LABEL_TEXT[label]) {
      return LABEL_TEXT[label];
    }
  }
  return "No resolution evidence is available.";
}
