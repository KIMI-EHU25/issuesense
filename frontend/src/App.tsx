import { useEffect, useRef, useState } from "react";

import { fetchRepositories, searchIssues } from "./api";
import type { RepositorySummary, SearchResponse } from "./contracts";
import ErrorNotice from "./ErrorNotice";
import { ERROR_MESSAGES, toUiError, type UiError } from "./errors";
import SearchResults from "./SearchResults";

const PREFERRED_REPOSITORY = "astral-sh/uv";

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

export default function App() {
  const [repositories, setRepositories] = useState<RepositorySummary[]>([]);
  const [repositoriesLoading, setRepositoriesLoading] = useState(true);
  const [repositoriesError, setRepositoriesError] = useState<UiError | null>(null);
  const [reloadCount, setReloadCount] = useState(0);
  const [repository, setRepository] = useState("");
  const [query, setQuery] = useState("");
  const [state, setState] = useState<SearchState>({ status: "idle" });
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
    if (state.status === "idle") {
      return;
    }
    const results = resultsRef.current;
    if (results === null) {
      return;
    }
    if (typeof results.scrollIntoView === "function") {
      results.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    results.focus({ preventScroll: true });
  }, [state.status]);

  async function runSearch() {
    if (state.status === "loading") {
      return;
    }
    if (!repository) {
      setState({ status: "error", error: { code: "repository_not_found", message: ERROR_MESSAGES.repository_not_found } });
      return;
    }
    if (query.trim() === "") {
      setState({ status: "error", error: { code: "empty_query", message: ERROR_MESSAGES.empty_query } });
      return;
    }
    const currentSequence = sequence.current + 1;
    sequence.current = currentSequence;
    setState({ status: "loading" });
    try {
      const response = await searchIssues({ repository, query });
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
    <div className="page">
      <header className="page-header">
        <h1>IssueSense</h1>
        <p className="tagline">
          Find similar historical GitHub issues and see, with sources, what is known about their
          resolution.
        </p>
      </header>

      <main>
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
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                  event.preventDefault();
                  void runSearch();
                }
              }}
              rows={12}
              placeholder="Paste a problem description or a long error message…"
              aria-describedby="query-hint"
              aria-keyshortcuts="Control+Enter Meta+Enter"
            />
            <p id="query-hint" className="field-hint">
              Up to 20,000 characters. Press Ctrl+Enter (Cmd+Enter on a Mac) to search.
            </p>
          </div>

          <button
            type="submit"
            className="search-button"
            disabled={state.status === "loading" || repositories.length === 0}
          >
            Search
          </button>
        </form>

        <section
          ref={resultsRef}
          className="results-region"
          aria-label="Search results"
          aria-live="polite"
          aria-busy={state.status === "loading"}
          tabIndex={-1}
        >
          <p role="status" className="status-line">
            {statusMessage(state)}
          </p>
          {state.status === "error" ? <ErrorNotice error={state.error} /> : null}
          {state.status === "done" ? <SearchResults response={state.response} /> : null}
        </section>
      </main>

      <footer className="page-footer">
        <p>
          Runs locally on 127.0.0.1. Issue text is untrusted data and is shown as plain text; links
          only point to github.com.
        </p>
      </footer>
    </div>
  );
}
