import type {
  ErrorResponse,
  IssueDetail,
  IssueEvidence,
  ReadinessResponse,
  RepositorySummary,
  SearchRequest,
  SearchResponse,
} from "./contracts";

export const API_BASE: string = (
  import.meta.env.VITE_API_BASE ??
  (import.meta.env.DEV ? "http://127.0.0.1:8010" : "")
).replace(/\/$/, "");

export class ApiClientError extends Error {
  readonly code: string;
  readonly requestId: string | undefined;

  constructor(code: string, message: string, requestId?: string) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.requestId = requestId;
  }
}

function isErrorResponse(value: unknown): value is ErrorResponse {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const candidate = value as { error?: unknown };
  if (typeof candidate.error !== "object" || candidate.error === null) {
    return false;
  }
  const error = candidate.error as {
    code?: unknown;
    message?: unknown;
    request_id?: unknown;
  };
  return (
    typeof error.code === "string" &&
    typeof error.message === "string" &&
    typeof error.request_id === "string"
  );
}

async function apiCall<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiClientError(
      "network_error",
      "Could not reach the local API. Is the server running on 127.0.0.1:8010?",
    );
  }

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    if (isErrorResponse(payload)) {
      throw new ApiClientError(
        payload.error.code,
        payload.error.message,
        payload.error.request_id,
      );
    }
    throw new ApiClientError("invalid_response", `The API returned HTTP ${response.status}.`);
  }

  if (payload === null) {
    throw new ApiClientError("invalid_response", "The API returned an unreadable response.");
  }
  return payload as T;
}

export async function fetchRepositories(): Promise<RepositorySummary[]> {
  const payload = await apiCall<unknown>("/api/v1/repositories");
  if (!Array.isArray(payload)) {
    throw new ApiClientError("invalid_response", "The repository list is not readable.");
  }
  return payload as RepositorySummary[];
}

function isReadinessResponse(value: unknown): value is ReadinessResponse {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const candidate = value as { ready?: unknown; database?: unknown; indexes?: unknown };
  return (
    typeof candidate.ready === "boolean" &&
    typeof candidate.database === "boolean" &&
    (candidate.indexes === undefined || Array.isArray(candidate.indexes))
  );
}

export async function fetchReadiness(): Promise<ReadinessResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/health/ready`);
  } catch {
    throw new ApiClientError(
      "network_error",
      "Could not reach the local API. Is the server running on 127.0.0.1:8010?",
    );
  }
  if (response.status !== 200 && response.status !== 503) {
    throw new ApiClientError("invalid_response", `The API returned HTTP ${response.status}.`);
  }
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new ApiClientError("invalid_response", "The readiness response is not readable.");
  }
  if (!isReadinessResponse(payload)) {
    throw new ApiClientError("invalid_response", "The readiness response is not readable.");
  }
  return payload;
}

export function searchIssues(request: SearchRequest): Promise<SearchResponse> {
  return apiCall<SearchResponse>("/api/v1/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
}

function issuePath(repository: string, number: number): string {
  const parts = repository.split("/");
  const owner = encodeURIComponent(parts[0] ?? "");
  const name = encodeURIComponent(parts[1] ?? "");
  return `/api/v1/issues/${owner}/${name}/${number}`;
}

export function fetchIssue(repository: string, number: number): Promise<IssueDetail> {
  return apiCall<IssueDetail>(issuePath(repository, number));
}

export function fetchEvidence(repository: string, number: number): Promise<IssueEvidence> {
  return apiCall<IssueEvidence>(`${issuePath(repository, number)}/evidence`);
}
