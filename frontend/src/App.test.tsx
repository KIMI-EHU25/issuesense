import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import type {
  ErrorCode,
  EvidenceItem,
  IssueDetail,
  IssueEvidence,
  SearchResponse,
} from "./contracts";
import { ERROR_MESSAGES } from "./errors";
import {
  evidenceOne,
  issueOne,
  makeSearchResponse,
  repository,
  searchResponse,
} from "./test/fixtures";

type Route = (
  url: string,
  init?: RequestInit,
) => Response | Promise<Response> | undefined;

function jsonResponse(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as Response;
}

function errorResponse(code: ErrorCode, message: string, requestId = "req-test"): Response {
  return jsonResponse(503, {
    api_version: "v1",
    error: { code, message, request_id: requestId },
  });
}

function installFetch(
  route: Route,
  repositories = [repository],
): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.endsWith("/api/v1/repositories")) {
      return Promise.resolve(jsonResponse(200, repositories));
    }
    const result = route(url, init);
    if (result === undefined) {
      throw new Error(`Unexpected fetch: ${url}`);
    }
    return Promise.resolve(result);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function searchRoute(response: SearchResponse = searchResponse): Route {
  return (url) => {
    if (url.endsWith("/api/v1/search")) {
      return jsonResponse(200, response);
    }
    return undefined;
  };
}

async function renderWithRepositories(): Promise<void> {
  render(<App />);
  await waitFor(() => {
    expect(screen.getByRole("button", { name: "Search" })).toBeEnabled();
  });
}

function fillQuery(query: string): void {
  fireEvent.change(screen.getByLabelText("Problem or error message"), {
    target: { value: query },
  });
}

function submitSearch(): void {
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("start and loading states", () => {
  it("shows the labelled form and the start state after repositories load", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();

    expect(screen.getByLabelText("Repository")).toHaveValue("example/widgets");
    expect(screen.getByLabelText("Problem or error message")).toHaveValue("");
    expect(screen.getByText(/Start here: choose a repository/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Search" })).toBeEnabled();

    const region = screen.getByRole("region", { name: "Search results" });
    expect(region).toHaveAttribute("aria-live", "polite");
    expect(region).toHaveAttribute("aria-busy", "false");
    expect(screen.queryByText("No results.")).toBeNull();
  });

  it("defaults to astral-sh/uv when it is stored", async () => {
    installFetch(searchRoute(), [
      { slug: "astral-sh/ruff", issue_count: 8540, last_synced_at: null },
      { slug: "astral-sh/uv", issue_count: 9556, last_synced_at: null },
    ]);
    await renderWithRepositories();

    expect(screen.getByLabelText("Repository")).toHaveValue("astral-sh/uv");
  });

  it("uses the first stored repository when astral-sh/uv is not present", async () => {
    installFetch(searchRoute(), [
      { slug: "astral-sh/ruff", issue_count: 8540, last_synced_at: null },
      { slug: "example/other", issue_count: 1, last_synced_at: null },
    ]);
    await renderWithRepositories();

    expect(screen.getByLabelText("Repository")).toHaveValue("astral-sh/ruff");
  });

  it("scrolls to and focuses the results region after a search", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();
    fillQuery("widget cache");
    const region = screen.getByRole("region", { name: "Search results" });
    const scrollIntoView = vi.fn();
    region.scrollIntoView = scrollIntoView as unknown as typeof region.scrollIntoView;

    submitSearch();

    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    expect(region).toHaveFocus();
    expect(scrollIntoView).toHaveBeenCalled();
    expect(scrollIntoView.mock.calls[0]?.[0]).toEqual({ behavior: "smooth", block: "start" });
  });

  it("shows a loading state while a search is pending", async () => {
    let release: (response: Response) => void = () => undefined;
    const pending = new Promise<Response>((resolve) => {
      release = resolve;
    });
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return pending;
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("widget cache is not cleared");

    submitSearch();

    expect(screen.getByText("Searching…")).toBeInTheDocument();
    const region = screen.getByRole("region", { name: "Search results" });
    expect(region).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Search" })).toBeDisabled();

    release(jsonResponse(200, searchResponse));

    expect(await screen.findByText("2 results.")).toBeInTheDocument();
    expect(region).toHaveAttribute("aria-busy", "false");
    expect(screen.getByRole("button", { name: "Search" })).toBeEnabled();
  });
});

describe("result states", () => {
  it("renders ranks, issue facts, resolution labels and every evidence category", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();
    fillQuery("widget cache is not cleared");
    submitSearch();

    expect(await screen.findByRole("heading", { name: "Widget cache is not cleared" })).toBeInTheDocument();
    expect(screen.getByText("Rank 1")).toBeInTheDocument();
    expect(screen.getByText("Closed — completed")).toBeInTheDocument();
    expect(screen.getByText("Open")).toBeInTheDocument();
    expect(screen.getByText("bug")).toBeInTheDocument();
    expect(screen.getByText("cache")).toBeInTheDocument();
    expect(screen.getByText("Closed by merged PR")).toBeInTheDocument();
    expect(screen.getAllByText("Evidence not checked")).toHaveLength(1);
    expect(screen.getByText("example/widgets #11 · Merged")).toBeInTheDocument();
    expect(screen.getByText("Kind: Workaround")).toBeInTheDocument();
    expect(screen.getByText("Role: member, as listed by GitHub")).toBeInTheDocument();
    expect(
      screen.getByText("Set WIDGET_CACHE=always before starting the widget service."),
    ).toBeInTheDocument();
    expect(screen.getByText("Duplicate of example/widgets #5")).toBeInTheDocument();
    expect(screen.getByText("2025-01-01")).toBeInTheDocument();
    expect(screen.getAllByText("2025-02-01").length).toBeGreaterThan(0);
    expect(screen.getByText(/Retriever used:/)).toHaveTextContent("bm25");
    expect(screen.getByText(/Test data:/)).toBeInTheDocument();

    const titleLink = screen.getByRole("link", { name: "Widget cache is not cleared" });
    expect(titleLink).toHaveAttribute("href", "https://github.com/example/widgets/issues/1");
    expect(titleLink).toHaveAttribute("target", "_blank");
    expect(titleLink).toHaveAttribute("rel", "noopener noreferrer");

    for (const link of screen.getAllByRole("link")) {
      expect(link.getAttribute("href")).toMatch(/^https:\/\/github\.com\//);
      expect(link).toHaveAttribute("rel", "noopener noreferrer");
      expect(link).toHaveAttribute("target", "_blank");
    }
  });

  it("shows a no-results state", async () => {
    installFetch(searchRoute(makeSearchResponse({ results: [], is_fixture: false })));
    await renderWithRepositories();
    fillQuery("nothing like this exists");
    submitSearch();

    expect(await screen.findByText("No results.")).toBeInTheDocument();
    expect(
      screen.getByText(
        "No similar issues found. Try different words from the problem or error message.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Widget cache is not cleared" })).toBeNull();
  });

  it("shows a sanitized error state with the useful message for the code", async () => {
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return errorResponse(
          "database_unavailable",
          "The local database is unavailable.",
          "req-42",
        );
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("anything");
    submitSearch();

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(ERROR_MESSAGES.database_unavailable);
    expect(alert).toHaveTextContent("Error code: database_unavailable");
    expect(alert).toHaveTextContent("Request ID: req-42");
    expect(screen.getByText("The search failed.")).toBeInTheDocument();
  });

  it("shows the evidence-not-available state without claiming there is no solution", async () => {
    installFetch(searchRoute(makeSearchResponse({ evidence_available: false })));
    await renderWithRepositories();
    fillQuery("widget");
    submitSearch();

    expect(
      await screen.findByText(/Evidence was not available for these results/),
    ).toBeInTheDocument();
    expect(screen.getAllByText("Evidence not checked").length).toBeGreaterThan(0);
    expect(document.body.textContent ?? "").not.toMatch(/no solution/i);
  });

  it("shows which retriever was used and why a fallback happened", async () => {
    installFetch(
      searchRoute(
        makeSearchResponse({
          is_fixture: false,
          retriever: {
            requested: null,
            used: "bm25",
            index_id: "fallback-index",
            fallback_reason: "model_missing",
          },
        }),
      ),
    );
    await renderWithRepositories();
    fillQuery("widget");
    submitSearch();

    expect(
      await screen.findByText(
        /Fallback: the configured default was unavailable \(model_missing\), so bm25 was used instead\./,
      ),
    ).toBeInTheDocument();
    expect(screen.getByText(/Retriever used:/)).toHaveTextContent("bm25");
    expect(screen.queryByText(/Test data:/)).toBeNull();
  });

  it("states when the query was shortened", async () => {
    installFetch(searchRoute(makeSearchResponse({ query_truncated: true })));
    await renderWithRepositories();
    fillQuery("widget");
    submitSearch();

    expect(
      await screen.findByText("The query was shortened before searching."),
    ).toBeInTheDocument();
  });
});

describe("keyboard and repository selection", () => {
  it("searches with Ctrl+Enter and Cmd+Enter but leaves plain Enter for newlines", async () => {
    const fetchMock = installFetch(searchRoute());
    await renderWithRepositories();
    const textarea = screen.getByLabelText("Problem or error message");
    fillQuery("widget cache");

    fireEvent.keyDown(textarea, { key: "Enter" });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    fireEvent.keyDown(textarea, { key: "Enter", ctrlKey: true });
    expect(
      await screen.findByRole("heading", { name: "Widget cache is not cleared" }),
    ).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    fireEvent.keyDown(textarea, { key: "Enter", metaKey: true });
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(3);
    });
  });

  it("sends the chosen repository and the exact query text", async () => {
    let captured: { repository?: string; query?: string } = {};
    installFetch(
      (url, init) => {
        if (url.endsWith("/api/v1/search")) {
          captured = JSON.parse(String(init?.body ?? "{}")) as {
            repository?: string;
            query?: string;
          };
          return jsonResponse(200, searchResponse);
        }
        return undefined;
      },
      [repository, { slug: "example/other", issue_count: 2, last_synced_at: null }],
    );
    await renderWithRepositories();
    fireEvent.change(screen.getByLabelText("Repository"), {
      target: { value: "example/other" },
    });
    fillQuery("a long error with spaces  and symbols <>");
    submitSearch();

    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    expect(captured.repository).toBe("example/other");
    expect(captured.query).toBe("a long error with spaces  and symbols <>");
  });

  it("keeps an empty query on the page without calling the search endpoint", async () => {
    const fetchMock = installFetch(searchRoute());
    await renderWithRepositories();
    submitSearch();

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(ERROR_MESSAGES.empty_query);
    expect(alert).toHaveTextContent("Error code: empty_query");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe("detail view", () => {
  const detail: IssueDetail = {
    summary: issueOne,
    body: "First body line\n<script>alert('detail')</script> second line",
    body_truncated: false,
  };

  it("loads the issue detail and its full evidence from the API", async () => {
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return jsonResponse(200, searchResponse);
      }
      if (url.endsWith("/api/v1/issues/example/widgets/1")) {
        return jsonResponse(200, detail);
      }
      if (url.endsWith("/api/v1/issues/example/widgets/1/evidence")) {
        return jsonResponse(200, evidenceOne);
      }
      return undefined;
    });
    const { container } = render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Search" })).toBeEnabled();
    });
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    const toggle = screen.getByRole("button", {
      name: "Show issue details for issue #1",
    });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);

    expect(await screen.findByLabelText("Issue body")).toHaveTextContent(
      "First body line",
    );
    expect(screen.getByRole("button", { name: "Hide issue details for issue #1" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
    expect(screen.getByRole("region", { name: "Issue detail for issue 1" })).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Open issue #1 on GitHub" }).length).toBeGreaterThan(
      1,
    );
    expect(container.querySelector("script")).toBeNull();
  });

  it("shows an error state when the detail request fails", async () => {
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return jsonResponse(200, searchResponse);
      }
      if (url.includes("/api/v1/issues/example/widgets/1")) {
        return errorResponse("issue_not_found", "The requested issue was not found.", "req-detail");
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    fireEvent.click(
      screen.getByRole("button", { name: "Show issue details for issue #1" }),
    );

    const alerts = await screen.findAllByRole("alert");
    expect(alerts.some((alert) => alert.textContent?.includes("req-detail"))).toBe(true);
    expect(
      alerts.some((alert) => alert.textContent?.includes("That issue is not stored")),
    ).toBe(true);
  });
});

describe("untrusted issue text", () => {
  it("renders hostile title, comment and javascript: URLs as plain text without dangerous links", async () => {
    const hostileComment: EvidenceItem = {
      category: "comment",
      source_url: "javascript:alert('source')",
      comment: {
        node_id: "IC_hostile",
        kind: "unclassified",
        author_role: "other",
        is_issue_author: false,
        created_at: "2025-01-01T00:00:00Z",
        excerpt: "<script>alert('excerpt')</script> <img src=x onerror=alert(1)>",
        excerpt_truncated: false,
        referenced_pull_requests: [],
      },
    };
    const hostileEvidence: IssueEvidence = {
      ...evidenceOne,
      items: [hostileComment],
      items_total: 1,
    };
    const hostileResponse = makeSearchResponse({
      results: [
        {
          rank: 1,
          issue: {
            ...issueOne,
            title: "<img src=x onerror=alert('title')> & <b>bold</b>",
            url: "javascript:alert('issue')",
          },
          evidence: hostileEvidence,
        },
      ],
    });
    installFetch(searchRoute(hostileResponse));
    const { container } = render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Search" })).toBeEnabled();
    });
    fillQuery("hostile");
    submitSearch();

    expect(
      await screen.findByText("<img src=x onerror=alert('title')> & <b>bold</b>"),
    ).toBeInTheDocument();
    expect(
      screen.getByText("<script>alert('excerpt')</script> <img src=x onerror=alert(1)>"),
    ).toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("b")).toBeNull();
    for (const anchor of container.querySelectorAll("a")) {
      expect(anchor.getAttribute("href") ?? "").toMatch(/^https:\/\/github\.com\//);
    }
    expect(container.innerHTML).not.toContain("javascript:alert");
    expect(screen.getByText(/Source link unavailable/)).toBeInTheDocument();
  });
});
