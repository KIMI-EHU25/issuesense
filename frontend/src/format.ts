import type {
  AuthorRole,
  CommentKind,
  IssueState,
  PullRequestState,
} from "./contracts";

const STATE_REASON_TEXT: Record<string, string> = {
  COMPLETED: "completed",
  NOT_PLANNED: "not planned",
  DUPLICATE: "duplicate",
  REOPENED: "reopened",
};

export function issueStateLabel(state: IssueState, reason?: string | null): string {
  const base = state === "OPEN" ? "Open" : "Closed";
  if (!reason) {
    return base;
  }
  const detail = STATE_REASON_TEXT[reason] ?? reason.toLowerCase().replaceAll("_", " ");
  return `${base} — ${detail}`;
}

export function formatDate(value?: string | null): string {
  if (!value) {
    return "—";
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return value;
  }
  return parsed.toISOString().slice(0, 10);
}

export function pullRequestStateLabel(state: PullRequestState): string {
  switch (state) {
    case "MERGED":
      return "Merged";
    case "CLOSED":
      return "Closed without merge";
    case "OPEN":
      return "Open";
  }
}

export function commentKindLabel(kind: CommentKind): string {
  switch (kind) {
    case "workaround":
      return "Workaround";
    case "explanation":
      return "Explanation";
    case "declined":
      return "Declined";
    case "fix_reference":
      return "Fix reference";
    case "unclassified":
      return "Unclassified";
  }
}

export function authorRoleText(role: AuthorRole): string {
  if (role === "other") {
    return "User, as listed by GitHub";
  }
  return `${role}, as listed by GitHub`;
}

export function authorGroupLabel(role: AuthorRole): string {
  if (role === "owner" || role === "member" || role === "collaborator") {
    return "Project team";
  }
  if (role === "bot") {
    return "Bot";
  }
  if (role === "unknown") {
    return "Unknown author";
  }
  return "GitHub user";
}
