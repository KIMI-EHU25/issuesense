import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import axe from "axe-core";
import { afterEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import type {
  ErrorCode,
  EvidenceItem,
  IndexStatus,
  IssueDetail,
  IssueEvidence,
  ReadinessResponse,
  RetrieverName,
  SearchResponse,
} from "./contracts";
import { ERROR_MESSAGES } from "./errors";
import { EXAMPLE_PROBLEMS } from "./SearchPage";
import {
  commentItem,
  evidenceNotFetched,
  evidenceOne,
  makeManyResults,
  issueOne,
  pullRequestItem,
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
    const result = route(url, init);
    if (result !== undefined) {
      return Promise.resolve(result);
    }
    if (url.endsWith("/api/v1/repositories")) {
      return Promise.resolve(jsonResponse(200, repositories));
    }
    if (url.endsWith("/health/ready")) {
      const readiness: ReadinessResponse = {
        api_version: "v1",
        ready: true,
        database: true,
        indexes: [
          {
            repository: "example/widgets",
            retriever: "bm25",
            status: "ready",
            index_id: "fixture-index",
            issue_count: 8,
          },
        ],
      };
      return Promise.resolve(jsonResponse(200, readiness));
    }
    throw new Error(`Unexpected fetch: ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function searchCalls(fetchMock: ReturnType<typeof vi.fn>): unknown[][] {
  return fetchMock.mock.calls.filter(
    (call) => typeof call[0] === "string" && call[0].endsWith("/api/v1/search"),
  );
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
  window.history.replaceState(null, "", "#/");
  window.sessionStorage.clear();
  window.localStorage.clear();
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
    expect(screen.getByText("Closed by PR #11 (merged)")).toBeInTheDocument();
    expect(screen.getByText("2025-01-01")).toBeInTheDocument();
    expect(screen.getByText(/Retriever used:/)).toHaveTextContent("bm25");
    expect(screen.getByText(/Test data:/)).toBeInTheDocument();
    expect(screen.getAllByText("Evidence not checked")).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: "Show issue details for issue #1" }));

    expect(screen.getByText("bug")).toBeInTheDocument();
    expect(screen.getByText("cache")).toBeInTheDocument();
    expect(screen.getByText("Closed by merged PR")).toBeInTheDocument();
    expect(screen.getByText("example/widgets #11 · Merged")).toBeInTheDocument();
    expect(
      screen.getByText(/^Comment from the project team \(member\) ·/),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Set WIDGET_CACHE=always before starting the widget service."),
    ).toBeInTheDocument();
    expect(screen.getByText("Duplicate of example/widgets #5")).toBeInTheDocument();
    expect(screen.getAllByText("2025-02-01").length).toBeGreaterThan(0);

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

  it("shows the newest comment under a state-only line with date, quote and source link", async () => {
    const baseComment = commentItem.comment;
    if (!baseComment) {
      throw new Error("the comment fixture is missing");
    }
    const olderCommentItem: EvidenceItem = {
      ...commentItem,
      comment: {
        ...baseComment,
        created_at: "2025-01-01T00:00:00Z",
        excerpt: "Older comment text.",
      },
    };
    const newestCommentItem: EvidenceItem = {
      ...commentItem,
      comment: {
        ...baseComment,
        kind: "unclassified",
        author_role: "member",
        is_issue_author: false,
        created_at: "2025-06-01T00:00:00Z",
        excerpt: "Newest comment text.",
      },
    };
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: ["closed_without_verified_fix"],
      availability: "complete",
      items: [pullRequestItem, olderCommentItem, newestCommentItem],
      items_total: 3,
    };
    installFetch(
      searchRoute(
        makeSearchResponse({
          results: [{ rank: 1, issue: issueOne, evidence }],
        }),
      ),
    );
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();

    expect(await screen.findByText("Closed without verified fix")).toBeInTheDocument();
    const preview = screen.getByText(/^Latest comment ·/);
    expect(preview).toHaveTextContent(
      'Latest comment · 2025-06-01 · "Newest comment text." · View on GitHub',
    );
    const source = within(preview).getByRole("link", { name: "View on GitHub" });
    expect(source).toHaveAttribute("href", commentItem.source_url);
    expect(preview.textContent ?? "").not.toMatch(
      /Comment from|project team|issue author|GitHub user|answer|solution|workaround|reason|recommended|team/i,
    );
    expect(screen.queryByText(/older comment text/i)).toBeNull();
  });

  it("calls it a Recent comment when availability is not complete", async () => {
    const baseComment = commentItem.comment;
    if (!baseComment) {
      throw new Error("the comment fixture is missing");
    }
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: ["reopened"],
      availability: "incomplete",
      items: [
        {
          ...commentItem,
          comment: { ...baseComment, excerpt: "A comment from an incomplete fetch." },
        },
      ],
      items_total: 1,
    };
    installFetch(
      searchRoute(
        makeSearchResponse({
          results: [{ rank: 1, issue: issueOne, evidence }],
        }),
      ),
    );
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();

    expect(await screen.findByText("Reopened after closing")).toBeInTheDocument();
    expect(screen.getByText(/^Recent comment ·/)).toHaveTextContent(
      'Recent comment · 2025-06-01 · "A comment from an incomplete fetch." · View on GitHub',
    );
    expect(screen.queryByText(/^Latest comment ·/)).toBeNull();
  });

  it("does not put a comment line under a PR or a duplicate result", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    expect(screen.queryByText(/Latest comment ·|Recent comment ·/)).toBeNull();
  });

  it("renders code in titles and comment excerpts as text nodes, never HTML", async () => {
    const baseComment = commentItem.comment;
    if (!baseComment) {
      throw new Error("the comment fixture is missing");
    }
    const codedIssue = { ...issueOne, title: "Use `uv add` and `--extra` safely" };
    const codedComment: EvidenceItem = {
      ...commentItem,
      comment: {
        ...baseComment,
        kind: "unclassified",
        excerpt: "Run `uv sync` then inspect `<img src=x onerror=alert(1)>`.",
      },
    };
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: ["closed_without_verified_fix"],
      items: [codedComment],
      items_total: 1,
    };
    const detail: IssueDetail = {
      summary: codedIssue,
      body: "Plain body text.",
      body_truncated: false,
    };
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return jsonResponse(
          200,
          makeSearchResponse({ results: [{ rank: 1, issue: codedIssue, evidence }] }),
        );
      }
      if (url.endsWith("/api/v1/issues/example/widgets/1")) {
        return jsonResponse(200, detail);
      }
      if (url.endsWith("/api/v1/issues/example/widgets/1/evidence")) {
        return jsonResponse(200, evidence);
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();

    const heading = await screen.findByRole("heading", { name: "Use uv add and --extra safely" });
    const titleCode = within(heading).getByText("uv add");
    expect(titleCode.tagName).toBe("CODE");
    expect(within(heading).getByText("--extra").tagName).toBe("CODE");

    fireEvent.click(screen.getByRole("button", { name: "Show issue details for issue #1" }));
    const excerpt = document.querySelector("blockquote.excerpt");
    expect(excerpt).not.toBeNull();
    expect(Array.from(excerpt?.querySelectorAll("code.inline-code") ?? []).map((node) => node.textContent))
      .toEqual(["uv sync", "<img src=x onerror=alert(1)>"]);
    expect(document.querySelector("img")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Open issue view for issue #1" }));
    const viewHeading = await screen.findByRole("heading", {
      name: "Use uv add and --extra safely",
    });
    expect(within(viewHeading).getByText("uv add").tagName).toBe("CODE");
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

  it("says once above the results when no result has checked evidence", async () => {
    const noChecked = makeManyResults(3).map((result) => ({
      ...result,
      evidence: { ...evidenceNotFetched, issue_node_id: result.issue.ref.node_id },
    }));
    installFetch(
      searchRoute(
        makeSearchResponse({ results: noChecked, evidence_available: false, is_fixture: false }),
      ),
    );
    await renderWithRepositories();
    fillQuery("widget");
    submitSearch();

    const message = await screen.findAllByText(
      "Resolution evidence has not been evaluated for this repository.",
    );
    expect(message).toHaveLength(1);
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
    expect(searchCalls(fetchMock)).toHaveLength(0);

    fireEvent.keyDown(textarea, { key: "Enter", ctrlKey: true });
    expect(
      await screen.findByRole("heading", { name: "Widget cache is not cleared" }),
    ).toBeInTheDocument();
    expect(searchCalls(fetchMock)).toHaveLength(1);

    fireEvent.keyDown(textarea, { key: "Enter", metaKey: true });
    await waitFor(() => {
      expect(searchCalls(fetchMock)).toHaveLength(2);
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
    expect(searchCalls(fetchMock)).toHaveLength(0);
  });
});

describe("issue view and address", () => {
  const detail: IssueDetail = {
    summary: issueOne,
    body: "First body line\n<script>alert('detail')</script> second line\n\n```python\nprint('<b>html</b>')\n```\nAfter the code block.",
    body_truncated: false,
  };

  function issueRoute(url: string): Response | undefined {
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
  }

  it("opens at its own address, loads detail and evidence, copies the link, and survives reload", async () => {
    installFetch(issueRoute);
    const first = render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Search" })).toBeEnabled();
    });
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    fireEvent.click(screen.getByRole("button", { name: "Open issue view for issue #1" }));

    await waitFor(() => {
      expect(window.location.hash).toBe("#/issue/example/widgets/1");
    });
    expect(screen.getByRole("region", { name: "Issue view" })).toBeInTheDocument();
    expect(await screen.findByLabelText("Issue body")).toHaveTextContent("First body line");
    expect(screen.getByLabelText("Code block")).toHaveTextContent("print('<b>html</b>')");
    expect(screen.getByText("python")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Widget cache is not cleared" })).toBeInTheDocument();
    expect(
      screen.getByText(/^Comment from the project team \(member\) ·/),
    ).toBeInTheDocument();
    expect(screen.getByText("Closed by merged PR")).toBeInTheDocument();

    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(window.navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
    fireEvent.click(screen.getByRole("button", { name: "Copy GitHub link" }));
    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith("https://github.com/example/widgets/issues/1");
    });
    expect(await screen.findByText("Copied the GitHub link.")).toBeInTheDocument();

    expect(first.container.querySelector("script")).toBeNull();
    expect(first.container.querySelector(".code-block b")).toBeNull();

    first.unmount();
    render(<App />);
    expect(await screen.findByLabelText("Issue body")).toHaveTextContent("First body line");
  });

  it("follows hash changes for back and forward", async () => {
    installFetch(issueRoute);
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    fireEvent.click(screen.getByRole("button", { name: "Open issue view for issue #1" }));
    await waitFor(() => {
      expect(window.location.hash).toBe("#/issue/example/widgets/1");
    });
    await screen.findByLabelText("Issue body");

    window.history.replaceState(null, "", "#/");
    await act(async () => {
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Widget cache is not cleared" })).toBeVisible();
    });
    expect(screen.queryByRole("region", { name: "Issue view" })).toBeNull();

    window.history.replaceState(null, "", "#/issue/example/widgets/1");
    await act(async () => {
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(await screen.findByLabelText("Issue body")).toHaveTextContent("First body line");
  });

  it("shows a useful error in the issue view and returns to search", async () => {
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
    fireEvent.click(screen.getByRole("button", { name: "Open issue view for issue #1" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(ERROR_MESSAGES.issue_not_found);
    expect(alert).toHaveTextContent("req-detail");

    fireEvent.click(screen.getByRole("button", { name: "Back to search" }));
    await waitFor(() => {
      expect(window.location.hash).toBe("#/");
    });
    expect(screen.getByRole("heading", { name: "Widget cache is not cleared" })).toBeInTheDocument();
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

    fireEvent.click(screen.getByRole("button", { name: "Show issue details for issue #1" }));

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


describe("scannable results and the search field", () => {
  it("offers three example problems on the first visit and searches on click", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();

    const examples = screen.getByRole("group", { name: "Example problems" });
    expect(within(examples).getAllByRole("button")).toHaveLength(3);
    expect(within(examples).getByRole("button", { name: EXAMPLE_PROBLEMS[0] })).toBeInTheDocument();

    fireEvent.click(within(examples).getByRole("button", { name: EXAMPLE_PROBLEMS[0] }));

    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    expect(screen.getByLabelText("Problem or error message")).toHaveValue(EXAMPLE_PROBLEMS[0]);
    expect(screen.queryByRole("group", { name: "Example problems" })).toBeNull();
  });

  it("shrinks the query field after a search and grows again when it is used", async () => {
    const fetchMock = installFetch(searchRoute());
    await renderWithRepositories();
    const textarea = screen.getByLabelText("Problem or error message");
    expect(textarea).toHaveAttribute("rows", "12");

    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    expect(textarea).toHaveAttribute("rows", "2");

    const searches = searchCalls(fetchMock).length;
    fireEvent.focus(textarea);
    expect(textarea).toHaveAttribute("rows", "12");
    fireEvent.change(textarea, { target: { value: "changed but not submitted" } });
    expect(searchCalls(fetchMock)).toHaveLength(searches);
    fireEvent.blur(textarea);
    expect(textarea).toHaveAttribute("rows", "2");
  });

  it("opens result details with the keyboard", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    expect(screen.queryByText(/Comment from the project team \(member\)/)).toBeNull();
    const button = screen.getByRole("button", { name: "Show issue details for issue #1" });
    button.focus();
    await userEvent.setup().keyboard("{Enter}");

    expect(
      screen.getByText(/^Comment from the project team \(member\) ·/),
    ).toBeInTheDocument();
    expect(button).toHaveAttribute("aria-expanded", "true");
  });
});

describe("result filters and pages", () => {
  it("asks for 50 results, shows 10 per page, filters without network calls, and clears in one click", async () => {
    let capturedLimit: number | undefined;
    const fetchMock = installFetch((url, init) => {
      if (url.endsWith("/api/v1/search")) {
        capturedLimit = (JSON.parse(String(init?.body ?? "{}")) as { limit?: number }).limit;
        return jsonResponse(200, makeSearchResponse({ results: makeManyResults(50), is_fixture: false }));
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("a problem in 50 results");
    submitSearch();

    expect(await screen.findByText("Filters apply to the 50 best results.")).toBeInTheDocument();
    expect(capturedLimit).toBe(50);
    expect(screen.getAllByRole("article")).toHaveLength(10);
    expect(screen.getByText("Rank 1")).toBeInTheDocument();
    expect(screen.queryByText("Rank 11")).toBeNull();
    expect(screen.getByText(/Page 1 of 5/)).toHaveTextContent("Showing 1–10 of 50");
    expect(screen.getByText(/Filters leave/)).toHaveTextContent("Filters leave 50 of 50 results.");

    fireEvent.click(screen.getByRole("button", { name: "Next page" }));
    expect(screen.getByText("Rank 11")).toBeInTheDocument();
    expect(screen.queryByText("Rank 1")).toBeNull();
    expect(screen.getByText(/Page 2 of 5/)).toBeInTheDocument();

    const stateSelect = screen.getByLabelText("State");
    expect(within(stateSelect).getByRole("option", { name: "Closed (25)" })).toBeInTheDocument();
    fireEvent.change(stateSelect, { target: { value: "CLOSED" } });
    expect(screen.getByText(/Filters leave/)).toHaveTextContent("Filters leave 25 of 50 results.");
    expect(screen.getByText(/Page 1 of 3/)).toBeInTheDocument();
    expect(screen.getAllByRole("article")).toHaveLength(10);

    const evidenceSelect = screen.getByLabelText("Evidence label");
    expect(
      within(evidenceSelect).getByRole("option", { name: "Documented workaround (5)" }),
    ).toBeInTheDocument();
    fireEvent.change(evidenceSelect, { target: { value: "documented_workaround" } });
    expect(screen.getByText(/Filters leave/)).toHaveTextContent("Filters leave 5 of 50 results.");

    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getByText(/Filters leave/)).toHaveTextContent("Filters leave 50 of 50 results.");
    expect(stateSelect).toHaveValue("ALL");
    expect(evidenceSelect).toHaveValue("");

    const issueLabelSelect = screen.getByLabelText("Issue label");
    expect(within(issueLabelSelect).getByRole("option", { name: "bug (25)" })).toBeInTheDocument();
    fireEvent.change(issueLabelSelect, { target: { value: "bug" } });
    expect(screen.getByText(/Filters leave/)).toHaveTextContent("Filters leave 25 of 50 results.");
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));

    fireEvent.change(screen.getByLabelText("Created from"), {
      target: { value: "2025-01-01" },
    });
    expect(screen.getByText(/Filters leave/)).toHaveTextContent("Filters leave 25 of 50 results.");
    expect(screen.getByText("Created from: 25 results.")).toBeInTheDocument();

    expect(searchCalls(fetchMock)).toHaveLength(1);
  });
});

describe("search method choice", () => {
  type MethodRequest = { retriever?: RetrieverName; limit?: number };

  function readinessWithDense(denseStatus: IndexStatus): ReadinessResponse {
    return {
      api_version: "v1",
      ready: denseStatus === "ready",
      database: true,
      indexes: [
        {
          repository: "example/widgets",
          retriever: "bm25",
          status: "ready",
          index_id: "bm25-index",
          issue_count: 8,
        },
        {
          repository: "example/widgets",
          retriever: "dense",
          status: denseStatus,
          index_id: denseStatus === "ready" ? "dense-index" : null,
          issue_count: denseStatus === "ready" ? 8 : null,
        },
      ],
    };
  }

  function methodRoute(
    requests: MethodRequest[],
    denseStatus: IndexStatus = "ready",
  ): Route {
    return (url, init) => {
      if (url.endsWith("/health/ready")) {
        return jsonResponse(200, readinessWithDense(denseStatus));
      }
      if (url.endsWith("/api/v1/search")) {
        const request = JSON.parse(String(init?.body ?? "{}")) as MethodRequest;
        requests.push(request);
        const requested = request.retriever ?? null;
        let used: RetrieverName = "bm25";
        let fallbackReason: IndexStatus | null = null;
        if (requested === "dense") {
          used = "dense";
        } else if (requested === null) {
          if (denseStatus === "ready") {
            used = "dense";
          } else {
            fallbackReason = denseStatus;
          }
        }
        return jsonResponse(
          200,
          makeSearchResponse({
            retriever: {
              requested,
              used,
              index_id: `${used}-index`,
              fallback_reason: fallbackReason,
            },
          }),
        );
      }
      return undefined;
    };
  }

  it("sends no method until the user chooses, then keeps the query and searches again with each choice", async () => {
    const requests: MethodRequest[] = [];
    installFetch(methodRoute(requests));
    await renderWithRepositories();

    const group = await screen.findByRole("group", { name: "Search method" });
    expect(within(group).getByRole("radio", { name: "Semantic Search" })).not.toBeChecked();
    expect(within(group).getByRole("radio", { name: "Keyword Search" })).not.toBeChecked();
    const semanticOption = within(group)
      .getByRole("radio", { name: "Semantic Search" })
      .closest("div.method-option");
    const keywordOption = within(group)
      .getByRole("radio", { name: "Keyword Search" })
      .closest("div.method-option");
    expect(semanticOption).not.toBeNull();
    expect(keywordOption).not.toBeNull();
    expect(within(semanticOption as HTMLElement).getByText("Default")).toBeInTheDocument();
    expect(within(keywordOption as HTMLElement).queryByText("Default")).toBeNull();
    expect(
      screen.getByText("Describe the problem in your own words."),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Search using error codes, identifiers or specific technical terms."),
    ).toBeInTheDocument();
    expect(
      screen.getByText("For exact error codes or option names, try Keyword Search."),
    ).toBeInTheDocument();

    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    expect(requests).toHaveLength(1);
    expect(requests[0]?.retriever).toBeUndefined();
    expect(requests[0]?.limit).toBe(50);
    expect(screen.getByText(/Retriever used:/)).toHaveTextContent("dense (Semantic Search)");
    expect(screen.queryByText(/You chose/)).toBeNull();

    fireEvent.click(screen.getByRole("radio", { name: "Keyword Search" }));
    await waitFor(() => {
      expect(requests).toHaveLength(2);
    });
    expect(requests[1]?.retriever).toBe("bm25");
    expect(screen.getByLabelText("Problem or error message")).toHaveValue("widget cache");
    expect(await screen.findByText("You chose Keyword Search.")).toBeInTheDocument();
    expect(screen.getByText(/Retriever used:/)).toHaveTextContent("bm25 (Keyword Search)");

    fireEvent.click(screen.getByRole("radio", { name: "Semantic Search" }));
    await waitFor(() => {
      expect(requests).toHaveLength(3);
    });
    expect(requests[2]?.retriever).toBe("dense");
    expect(screen.getByLabelText("Problem or error message")).toHaveValue("widget cache");
    expect(await screen.findByText("You chose Semantic Search.")).toBeInTheDocument();
    expect(window.sessionStorage.getItem("issuesense.search-method")).toBe("dense");
  });

  it("remembers the chosen method for the session", async () => {
    window.sessionStorage.setItem("issuesense.search-method", "bm25");
    const requests: MethodRequest[] = [];
    installFetch(methodRoute(requests));
    await renderWithRepositories();

    const group = await screen.findByRole("group", { name: "Search method" });
    expect(within(group).getByRole("radio", { name: "Keyword Search" })).toBeChecked();
    expect(within(group).getByRole("radio", { name: "Semantic Search" })).not.toBeChecked();
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    expect(requests[0]?.retriever).toBe("bm25");
  });

  it("does not switch from Keyword Search because the query looks like an error code", async () => {
    const requests: MethodRequest[] = [];
    installFetch(methodRoute(requests));
    await renderWithRepositories();
    await screen.findByRole("group", { name: "Search method" });

    fireEvent.click(screen.getByRole("radio", { name: "Keyword Search" }));
    fillQuery("error E1234 unknown option --no-cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    expect(requests[0]?.retriever).toBe("bm25");
    expect(screen.getByRole("radio", { name: "Keyword Search" })).toBeChecked();
  });

  it.each<[IndexStatus, string]>([
    ["loading", "index loading"],
    ["missing", "index missing"],
    ["incompatible", "index incompatible"],
    ["model_missing", "model missing"],
  ])(
    "shows Semantic Search as not available when %s and offers Keyword Search",
    async (status, reason) => {
      const requests: MethodRequest[] = [];
      installFetch(methodRoute(requests, status));
      await renderWithRepositories();

      const group = await screen.findByRole("group", { name: "Search method" });
      expect(within(group).getByRole("radio", { name: "Semantic Search" })).toBeDisabled();
      expect(within(group).getByRole("radio", { name: "Keyword Search" })).toBeEnabled();
      expect(screen.getByText(`Not available (${reason})`)).toBeInTheDocument();
      expect(screen.queryByText("Default")).toBeNull();

      fillQuery("widget cache");
      submitSearch();
      await screen.findByRole("heading", { name: "Widget cache is not cleared" });

      expect(requests[0]?.retriever).toBeUndefined();
      expect(
        await screen.findByText(
          `Semantic Search was not available (${reason}). These are Keyword Search results.`,
        ),
      ).toBeInTheDocument();
      expect(screen.getByText(/Retriever used:/)).toHaveTextContent("bm25 (Keyword Search)");
      expect(screen.queryByText(/You chose/)).toBeNull();
    },
  );

  it("shows no method choice when only Keyword Search exists", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(screen.queryByRole("group", { name: "Search method" })).toBeNull();
    expect(screen.queryByText("Semantic Search")).toBeNull();
    expect(screen.queryByText("Keyword Search")).toBeNull();
  });

  it("names Keyword Search when the server replaces the chosen Semantic Search", async () => {
    let sentRetriever: RetrieverName | undefined;
    installFetch((url, init) => {
      if (url.endsWith("/health/ready")) {
        return jsonResponse(200, readinessWithDense("ready"));
      }
      if (url.endsWith("/api/v1/search")) {
        const request = JSON.parse(String(init?.body ?? "{}")) as MethodRequest;
        sentRetriever = request.retriever;
        return jsonResponse(
          200,
          makeSearchResponse({
            retriever: {
              requested: "dense",
              used: "bm25",
              index_id: "bm25-index",
              fallback_reason: "model_missing",
            },
          }),
        );
      }
      return undefined;
    });
    await renderWithRepositories();
    await screen.findByRole("group", { name: "Search method" });
    fillQuery("widget cache");
    fireEvent.click(screen.getByRole("radio", { name: "Semantic Search" }));
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    expect(sentRetriever).toBe("dense");
    expect(
      await screen.findByText(
        "Semantic Search was not available (model missing). These are Keyword Search results.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText("You chose Semantic Search.")).toBeNull();
    expect(screen.getByRole("radio", { name: "Semantic Search" })).toBeChecked();
  });

  it("finds no serious axe violation with the method group", async () => {
    const requests: MethodRequest[] = [];
    installFetch(methodRoute(requests));
    await renderWithRepositories();
    await screen.findByRole("group", { name: "Search method" });
    expect(await seriousAxeViolations()).toEqual([]);

    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    expect(await seriousAxeViolations()).toEqual([]);
  });

  it("says when the server used a method different from the expected one", async () => {
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return jsonResponse(
          200,
          makeSearchResponse({
            retriever: {
              requested: null,
              used: "hybrid",
              index_id: "hybrid-index",
              fallback_reason: null,
            },
          }),
        );
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("widget");
    submitSearch();

    expect(
      await screen.findByText(
        "The server used Hybrid Search instead of the expected Keyword Search.",
      ),
    ).toBeInTheDocument();
  });
});

describe("retryable page errors", () => {
  it("shows a loading-index error with a Try again action that searches again", async () => {
    let attempts = 0;
    const fetchMock = installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        attempts += 1;
        if (attempts === 1) {
          return errorResponse("index_loading", "The search index is still loading.", "req-load");
        }
        return jsonResponse(200, searchResponse);
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("widget");
    submitSearch();

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(ERROR_MESSAGES.index_loading);
    fireEvent.click(within(alert).getByRole("button", { name: "Try again" }));

    expect(await screen.findByRole("heading", { name: "Widget cache is not cleared" })).toBeInTheDocument();
    expect(searchCalls(fetchMock)).toHaveLength(2);
  });
});


describe("wording and privacy regressions", () => {
  it("never puts the query in the address or in browser storage", async () => {
    const privateMarker = "PRIVATE_QUERY_MARKER_81f3";
    installFetch(searchRoute());
    await renderWithRepositories();
    fillQuery(privateMarker);
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    expect(window.location.href).not.toContain(privateMarker);
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).not.toContain(privateMarker);
  });

  it("shows 'Evidence not checked' once even when that result is expanded", async () => {
    installFetch(searchRoute());
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });

    expect(screen.getAllByText("Evidence not checked")).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "Show issue details for issue #2" }));
    expect(screen.getByText(/Evidence has not been fetched for this issue/)).toBeInTheDocument();
    expect(screen.getAllByText("Evidence not checked")).toHaveLength(1);
  });
});

async function seriousAxeViolations(): Promise<string[]> {
  const results = await axe.run(document, {
    rules: { "color-contrast": { enabled: false } },
  });
  return results.violations
    .filter((violation) => violation.impact === "serious" || violation.impact === "critical")
    .map((violation) => `${violation.id}: ${violation.help} (${violation.nodes.length})`);
}

describe("axe-core accessibility in the page tests", () => {
  it("finds no serious violation on the first visit or the results page", async () => {
    installFetch(searchRoute(makeSearchResponse({ results: makeManyResults(50), is_fixture: false })));
    await renderWithRepositories();
    expect(await seriousAxeViolations()).toEqual([]);

    fillQuery("widget cache");
    submitSearch();
    await screen.findByText("Filters apply to the 50 best results.");
    expect(await seriousAxeViolations()).toEqual([]);
  });

  it("finds no serious violation in the opened result and the issue view", async () => {
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return jsonResponse(200, searchResponse);
      }
      if (url.endsWith("/api/v1/issues/example/widgets/1")) {
        return jsonResponse(200, {
          summary: issueOne,
          body: "Body text\n```python\nprint('x')\n```",
          body_truncated: false,
        });
      }
      if (url.endsWith("/api/v1/issues/example/widgets/1/evidence")) {
        return jsonResponse(200, evidenceOne);
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("widget cache");
    submitSearch();
    await screen.findByRole("heading", { name: "Widget cache is not cleared" });
    fireEvent.click(screen.getByRole("button", { name: "Show issue details for issue #1" }));
    expect(
      screen.getByText(/^Comment from the project team \(member\) ·/),
    ).toBeInTheDocument();
    expect(await seriousAxeViolations()).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: "Open issue view for issue #1" }));
    expect(await screen.findByLabelText("Issue body")).toBeInTheDocument();
    expect(await seriousAxeViolations()).toEqual([]);
  });

  it("finds no serious violation in the error state", async () => {
    installFetch((url) => {
      if (url.endsWith("/api/v1/search")) {
        return errorResponse("database_unavailable", "The local database is unavailable.", "req-axe");
      }
      return undefined;
    });
    await renderWithRepositories();
    fillQuery("widget");
    submitSearch();
    await screen.findByRole("alert");
    expect(await seriousAxeViolations()).toEqual([]);
  });
});
