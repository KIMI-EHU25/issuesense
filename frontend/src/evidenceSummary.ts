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

/** The one neutral author phrase used for comment previews and details. */
export function commentAuthorPhrase(comment: CommentEvidence): string {
  if (PROJECT_TEAM_ROLES.has(comment.author_role)) {
    return "the project team";
  }
  if (comment.is_issue_author) {
    return "the issue author";
  }
  return "a GitHub user";
}

/** The first comment in server order, regardless of its label or kind. */
export function firstComment(evidence: IssueEvidence): CommentEvidence | null {
  for (const item of evidence.items ?? []) {
    if (item.comment) {
      return item.comment;
    }
  }
  return null;
}

export function commentPreviewLine(evidence: IssueEvidence): string | null {
  const comment = firstComment(evidence);
  if (!comment || comment.excerpt.trim() === "") {
    return null;
  }
  return `Comment from ${commentAuthorPhrase(comment)}: "${firstWords(comment.excerpt)}"`;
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
