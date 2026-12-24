import { useEffect, useRef, useState } from "react";

import { fetchReadiness, fetchRepositories, searchIssues } from "./api";
import type { RepositorySummary, RetrieverName, SearchResponse } from "./contracts";
import ErrorNotice from "./ErrorNotice";
import { ERROR_MESSAGES, toUiError, type UiError } from "./errors";
import SearchResults from "./SearchResults";

const PREFERRED_REPOSITORY = "astral-sh/uv";
const RESULT_LIMIT = 50;
const RETRYABLE_CODES = new Set(["index_loading", "database_unavailable", "internal_error"]);

export const EXAMPLE_PROBLEMS = [
  "uv sync fails with Permission denied",
  "uv cannot find Python when creating a virtual environment",
  "uv lock is very slow in a large workspace",
] as const;

type SearchState =
  | { readonly status: "idle" }
  | { readonly status: "loading" }
  | { readonly status: "done"; readonly response: SearchResponse }
  | { readonly status: "error"; readonly error: UiError };

function statusMessage(state: SearchState): string {
  switch (state.status) {
    case "idle":
      return "Start here: choose a repository, paste a problem or a long error message, then search.";
    case "loading":
      return "Searching…";
    case "error":
      return "The search failed.";
    case "done": {
      const count = state.response.results?.length ?? 0;
      return count === 0
        ? "No results."
        : `${count} ${count === 1 ? "result" : "results"}.`;
    }
  }
}

interface SearchPageProps {
  readonly onOpenIssue: (repository: string, number: number) => void;
}

export default function SearchPage({ onOpenIssue }: SearchPageProps) {
  const [repositories, setRepositories] = useState<RepositorySummary[]>([]);
  const [repositoriesLoading, setRepositoriesLoading] = useState(true);
  const [repositoriesError, setRepositoriesError] = useState<UiError | null>(null);
  const [reloadCount, setReloadCount] = useState(0);
  const [repository, setRepository] = useState("");
  const [query, setQuery] = useState("");
  const [state, setState] = useState<SearchState>({ status: "idle" });
  const [method, setMethod] = useState<RetrieverName>("bm25");
  const [readyRetrievers, setReadyRetrievers] = useState<string[]>([]);
  const [queryFocused, setQueryFocused] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const sequence = useRef(0);
  const resultsRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    setRepositoriesLoading(true);
    fetchRepositories()
      .then((loaded) => {
        if (cancelled) {
          return;
        }
        setRepositories(loaded);
        setRepositoriesError(null);
        setRepositoriesLoading(false);
        setRepository((current) => {
          if (current && loaded.some((entry) => entry.slug === current)) {
            return current;
          }
          const preferred =
            loaded.find((entry) => entry.slug === PREFERRED_REPOSITORY) ?? loaded[0];
          return preferred?.slug ?? "";
        });
      })
      .catch((error: unknown) => {
        if (cancelled) {
          return;
        }
        setRepositories([]);
        setRepositoriesError(toUiError(error));
        setRepositoriesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [reloadCount]);

  useEffect(() => {
    let cancelled = false;
    fetchReadiness()
      .then((readiness) => {
        if (cancelled) {
          return;
        }
        const ready = new Set<string>();
        for (const index of readiness.indexes ?? []) {
          if (index.status === "ready") {
            ready.add(index.retriever);
          }
        }
        setReadyRetrievers([...ready]);
      })
      .catch(() => {
        if (!cancelled) {
          setReadyRetrievers([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [reloadCount]);

  useEffect(() => {
    if (state.status === "idle") {
      return;
    }
    const results = resultsRef.current;
    if (results === null) {
      return;
    }
    if (typeof results.scrollIntoView === "function") {
      const reduceMotion =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      results.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    }
    results.focus({ preventScroll: true });
  }, [state.status]);

  const methodChoiceAvailable =
    readyRetrievers.includes("dense") && readyRetrievers.includes("bm25");
  const compactQuery = hasSearched && !queryFocused;

  async function runSearch(queryOverride?: string) {
    if (state.status === "loading") {
      return;
    }
    const effectiveQuery = queryOverride ?? query;
    if (!repository) {
      setState({
        status: "error",
        error: { code: "repository_not_found", message: ERROR_MESSAGES.repository_not_found },
      });
      return;
    }
    if (effectiveQuery.trim() === "") {
      setState({
        status: "error",
        error: { code: "empty_query", message: ERROR_MESSAGES.empty_query },
      });
      return;
    }
    if (queryOverride !== undefined) {
      setQuery(queryOverride);
    }
    const currentSequence = sequence.current + 1;
    sequence.current = currentSequence;
    setHasSearched(true);
    setQueryFocused(false);
    setState({ status: "loading" });
    try {
      const response = await searchIssues({
        repository,
        query: effectiveQuery,
        limit: RESULT_LIMIT,
        ...(methodChoiceAvailable ? { retriever: method } : {}),
      });
      if (sequence.current === currentSequence) {
        setState({ status: "done", response });
      }
    } catch (error) {
      if (sequence.current === currentSequence) {
        setState({ status: "error", error: toUiError(error) });
      }
    }
  }

  return (
    <div className={`search-page${hasSearched ? " has-results" : ""}`}>
      <section className="search-panel" aria-labelledby="search-heading">
        <h2 id="search-heading" className="section-heading">
          Search
        </h2>
        <form
          className="search-form"
          aria-label="Search issues"
          onSubmit={(event) => {
            event.preventDefault();
            void runSearch();
          }}
        >
          <div className="field">
            <label htmlFor="repository">Repository</label>
            <select
              id="repository"
              value={repository}
              onChange={(event) => setRepository(event.target.value)}
              disabled={repositories.length === 0}
            >
              {repositories.length === 0 ? (
                <option value="">
                  {repositoriesLoading ? "Loading repositories…" : "No repositories available"}
                </option>
              ) : null}
              {repositories.map((entry) => (
                <option key={entry.slug} value={entry.slug}>
                  {entry.slug} ({entry.issue_count} issues)
                </option>
              ))}
            </select>
            {repositoriesError ? (
              <div className="repository-error">
                <ErrorNotice error={repositoriesError} />
                <button type="button" onClick={() => setReloadCount((value) => value + 1)}>
                  Retry loading repositories
                </button>
              </div>
            ) : null}
            {!repositoriesLoading && !repositoriesError && repositories.length === 0 ? (
              <p className="field-hint">
                No repositories are stored yet. Ingest a repository into the local database first.
              </p>
            ) : null}
          </div>

          <div className="field">
            <label htmlFor="query">Problem or error message</label>
            <textarea
              id="query"
              className={`query-input${compactQuery ? " compact" : ""}`}
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              onFocus={() => setQueryFocused(true)}
              onBlur={() => setQueryFocused(false)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                  event.preventDefault();
                  void runSearch();
                }
              }}
              rows={compactQuery ? 2 : 12}
              placeholder="Paste a problem description or a long error message…"
              aria-describedby="query-hint"
              aria-keyshortcuts="Control+Enter Meta+Enter"
            />
            <p id="query-hint" className="field-hint">
              Up to 20,000 characters. Press Ctrl+Enter (Cmd+Enter on a Mac) to search.
            </p>
          </div>

          {methodChoiceAvailable ? (
            <fieldset className="method-choice">
              <legend>Search method</legend>
              <div className="method-options">
                <label className="radio-label">
                  <input
                    type="radio"
                    name="retriever"
                    value="dense"
                    checked={method === "dense"}
                    onChange={() => setMethod("dense")}
                  />
                  By meaning
                </label>
                <label className="radio-label">
                  <input
                    type="radio"
                    name="retriever"
                    value="bm25"
                    checked={method === "bm25"}
                    onChange={() => setMethod("bm25")}
                  />
                  Exact words
                </label>
              </div>
              <p className="field-hint">
                Use By meaning for a description in your own words; use Exact words when you know
                the error wording.
              </p>
            </fieldset>
          ) : null}

          <div className="search-actions">
            <button
              type="submit"
              className="search-button"
              disabled={state.status === "loading" || repositories.length === 0}
            >
              Search
            </button>
            {state.status === "idle" ? (
              <div className="examples" role="group" aria-label="Example problems">
                <p className="examples-title">New here? Try an example:</p>
                <ul className="example-list">
                  {EXAMPLE_PROBLEMS.map((example) => (
                    <li key={example}>
                      <button
                        type="button"
                        className="example-button"
                        disabled={repositories.length === 0}
                        onClick={() => {
                          void runSearch(example);
                        }}
                      >
                        {example}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        </form>
      </section>

      <section
        id="results"
        ref={resultsRef}
        className="results-region"
        aria-labelledby="results-heading"
        aria-live="polite"
        aria-busy={state.status === "loading"}
        tabIndex={-1}
      >
        <h2 id="results-heading" className="sr-only">
          Search results
        </h2>
        <p role="status" className="status-line">
          {statusMessage(state)}
        </p>
        {state.status === "error" ? (
          <ErrorNotice
            error={state.error}
            onRetry={
              RETRYABLE_CODES.has(state.error.code) ? () => void runSearch() : undefined
            }
          />
        ) : null}
        {state.status === "done" ? (
          <SearchResults response={state.response} onOpenIssue={onOpenIssue} />
        ) : null}
      </section>
    </div>
  );
}
