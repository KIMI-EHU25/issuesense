import type { IndexStatus, RetrieverName } from "./contracts";

export const SEARCH_METHOD_LABEL: Record<RetrieverName, string> = {
  dense: "Semantic Search",
  bm25: "Keyword Search",
  hybrid: "Hybrid Search",
};

export const SEARCH_METHOD_DESCRIPTION: Record<RetrieverName, string> = {
  dense: "Describe the problem in your own words.",
  bm25: "Search using error codes, identifiers or specific technical terms.",
  hybrid: "Combine semantic and keyword ranking.",
};

export const METHOD_HINT = "For exact error codes or option names, try Keyword Search.";

export function searchMethodLabel(name: RetrieverName): string {
  return SEARCH_METHOD_LABEL[name];
}

export function indexStatusReason(status: IndexStatus): string {
  switch (status) {
    case "ready":
      return "ready";
    case "loading":
      return "index loading";
    case "missing":
      return "index missing";
    case "incompatible":
      return "index incompatible";
    case "model_missing":
      return "model missing";
  }
}

export interface MethodContext {
  readonly chosenMethod: RetrieverName | null;
  readonly denseListed: boolean;
  readonly denseReady: boolean;
  readonly denseReason: string | null;
  readonly bm25Listed: boolean;
  readonly bm25Ready: boolean;
  readonly bm25Reason: string | null;
}

export interface ReplacementMessageInput extends MethodContext {
  readonly used: RetrieverName;
  readonly fallbackReason: IndexStatus | null;
}

function unavailableReason(
  explicit: string | null,
  fallbackReason: IndexStatus | null,
): string | null {
  if (explicit) {
    return explicit;
  }
  return fallbackReason ? indexStatusReason(fallbackReason) : null;
}

/**
 * Name a server-side replacement or fallback. An explicit user choice is not a
 * replacement, so there is no message for it; a server replacement uses the
 * "was not available (reason). These are ... results." wording.
 */
export function serverReplacementMessage(input: ReplacementMessageInput): string | null {
  const { chosenMethod, used } = input;
  if (chosenMethod !== null) {
    if (used === chosenMethod) {
      return null;
    }
    const reason =
      chosenMethod === "dense"
        ? input.denseReason
        : chosenMethod === "bm25"
          ? input.bm25Reason
          : null;
    const reasonText = unavailableReason(reason, input.fallbackReason);
    if (reasonText) {
      return `${searchMethodLabel(chosenMethod)} was not available (${reasonText}). These are ${searchMethodLabel(used)} results.`;
    }
    return `The server used ${searchMethodLabel(used)} instead of the requested ${searchMethodLabel(chosenMethod)}.`;
  }

  if (input.denseListed) {
    if (used === "dense") {
      return null;
    }
    if (used === "bm25") {
      const reason = unavailableReason(input.denseReason, input.fallbackReason);
      if (reason) {
        return `Semantic Search was not available (${reason}). These are Keyword Search results.`;
      }
      return "The server used Keyword Search instead of the expected Semantic Search.";
    }
    const expected = input.denseReady ? "Semantic Search" : "Keyword Search";
    return `The server used ${searchMethodLabel(used)} instead of the expected ${expected}.`;
  }

  if (used === "bm25") {
    return null;
  }
  return `The server used ${searchMethodLabel(used)} instead of the expected Keyword Search.`;
}
