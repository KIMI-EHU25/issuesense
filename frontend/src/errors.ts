import type { ErrorCode } from "./contracts";

export interface UiError {
  readonly code: string;
  readonly message: string;
  readonly requestId?: string;
}

export const ERROR_MESSAGES: Record<ErrorCode, string> = {
  invalid_request: "The request was not valid. Choose a repository and enter a query, then try again.",
  empty_query: "Enter a problem or error message before searching.",
  query_too_long: "The query is too long. Shorten it to 20,000 characters or fewer.",
  repository_not_found: "That repository is not available in this local database.",
  issue_not_found: "That issue is not stored in this local database.",
  index_missing:
    "The search index for this repository is missing. Build it with the issuesense index command, then try again.",
  index_incompatible:
    "The search index does not match the stored issues. Rebuild it with the issuesense index command.",
  index_loading: "The search index is still loading. Wait a moment and try again.",
  model_missing: "The retrieval model needed for this search is not installed.",
  database_unavailable:
    "The local database is unavailable. Start it and try again; the next search reconnects automatically.",
  internal_error: "The server could not complete the request. Try again.",
};

export function errorMessageFor(error: UiError): string {
  const known = ERROR_MESSAGES as Record<string, string | undefined>;
  return known[error.code] ?? error.message;
}

export function toUiError(error: unknown): UiError {
  if (typeof error === "object" && error !== null) {
    const candidate = error as {
      code?: unknown;
      message?: unknown;
      requestId?: unknown;
    };
    if (typeof candidate.code === "string") {
      return {
        code: candidate.code,
        message: typeof candidate.message === "string" ? candidate.message : "The request failed.",
        requestId:
          typeof candidate.requestId === "string" ? candidate.requestId : undefined,
      };
    }
  }
  return { code: "internal_error", message: ERROR_MESSAGES.internal_error };
}
