export type Route =
  | { readonly kind: "search" }
  | { readonly kind: "issue"; readonly repository: string; readonly number: number };

const ISSUE_ROUTE = /^#\/issue\/([^/]+)\/([^/]+)\/([0-9]+)$/;

export function parseRoute(hash: string): Route {
  const match = ISSUE_ROUTE.exec(hash);
  if (!match) {
    return { kind: "search" };
  }
  try {
    const owner = decodeURIComponent(match[1] ?? "");
    const name = decodeURIComponent(match[2] ?? "");
    const number = Number(match[3]);
    if (!Number.isSafeInteger(number) || number < 1) {
      return { kind: "search" };
    }
    return { kind: "issue", repository: `${owner}/${name}`, number };
  } catch {
    return { kind: "search" };
  }
}

export function issueRoute(repository: string, number: number): string {
  const [owner = "", name = ""] = repository.split("/");
  return `#/issue/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/${number}`;
}
