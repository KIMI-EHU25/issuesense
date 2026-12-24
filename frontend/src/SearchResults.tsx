import { useEffect, useMemo, useState } from "react";

import type {
  IssueState,
  ResolutionLabel,
  RetrieverUse,
  SearchResponse,
  SearchResult,
} from "./contracts";
import labelText from "./labels.json";
import ResultCard from "./ResultCard";
import {
  type MethodContext,
  searchMethodLabel,
  serverReplacementMessage,
} from "./retrievers";

const LABEL_TEXT: Record<string, string> = labelText;
const PAGE_SIZE = 10;

type StateFilter = "ALL" | IssueState;

interface Filters {
  readonly state: StateFilter;
  readonly evidenceLabel: string;
  readonly issueLabel: string;
  readonly fromDate: string;
  readonly toDate: string;
}

const EMPTY_FILTERS: Filters = {
  state: "ALL",
  evidenceLabel: "",
  issueLabel: "",
  fromDate: "",
  toDate: "",
};

function matchesFilters(result: SearchResult, filters: Filters): boolean {
  const issue = result.issue;
  if (filters.state !== "ALL" && issue.state !== filters.state) {
    return false;
  }
  if (
    filters.evidenceLabel &&
    !(result.evidence.labels ?? []).includes(filters.evidenceLabel as ResolutionLabel)
  ) {
    return false;
  }
  if (filters.issueLabel && !(issue.labels ?? []).includes(filters.issueLabel)) {
    return false;
  }
  const created = issue.created_at.slice(0, 10);
  if (filters.fromDate && created < filters.fromDate) {
    return false;
  }
  if (filters.toDate && created > filters.toDate) {
    return false;
  }
  return true;
}

function hasActiveFilters(filters: Filters): boolean {
  return (
    filters.state !== "ALL" ||
    filters.evidenceLabel !== "" ||
    filters.issueLabel !== "" ||
    filters.fromDate !== "" ||
    filters.toDate !== ""
  );
}

function sortedUnique(values: Iterable<string>): string[] {
  return [...new Set(values)].sort((left, right) => left.localeCompare(right));
}

function RetrieverNote({
  retriever,
  methodContext,
}: {
  readonly retriever: RetrieverUse;
  readonly methodContext: MethodContext;
}) {
  const used = retriever.used;
  const chosen = methodContext.chosenMethod;
  const replacement = serverReplacementMessage({
    ...methodContext,
    used,
    fallbackReason: retriever.fallback_reason ?? null,
  });
  return (
    <div className="retriever-note">
      <p>
        Retriever used: <strong>{used}</strong> ({searchMethodLabel(used)})
      </p>
      {chosen !== null && chosen === used ? (
        <p className="method-chosen">You chose {searchMethodLabel(chosen)}.</p>
      ) : null}
      {replacement ? <p className="method-replacement">{replacement}</p> : null}
      {!replacement && retriever.fallback_reason ? (
        <p>
          Fallback: the configured default was unavailable ({retriever.fallback_reason}), so {used}{" "}
          was used instead.
        </p>
      ) : null}
    </div>
  );
}

interface SearchResultsProps {
  readonly response: SearchResponse;
  readonly onOpenIssue: (repository: string, number: number) => void;
  readonly methodContext: MethodContext;
}

export default function SearchResults({
  response,
  onOpenIssue,
  methodContext,
}: SearchResultsProps) {
  const results = response.results ?? [];
  const [filters, setFilters] = useState<Filters>(EMPTY_FILTERS);
  const [page, setPage] = useState(1);
  const hasCheckedEvidence = results.some((result) => {
    const availability = result.evidence.availability;
    return availability === "complete" || availability === "incomplete";
  });
  const noCheckedEvidence = results.length > 0 && !hasCheckedEvidence;

  useEffect(() => {
    setFilters(EMPTY_FILTERS);
    setPage(1);
  }, [response]);

  const evidenceLabels = useMemo(
    () =>
      sortedUnique(
        results.flatMap((result) => result.evidence.labels ?? []),
      ),
    [results],
  );
  const issueLabels = useMemo(
    () =>
      sortedUnique(
        results.flatMap((result) => result.issue.labels ?? []),
      ),
    [results],
  );

  const filtered = useMemo(
    () => results.filter((result) => matchesFilters(result, filters)),
    [results, filters],
  );
  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount);
  const pageStart = (safePage - 1) * PAGE_SIZE;
  const visible = filtered.slice(pageStart, pageStart + PAGE_SIZE);

  function countFor(candidate: Filters): number {
    return results.filter((result) => matchesFilters(result, candidate)).length;
  }

  function clearFilters() {
    setFilters(EMPTY_FILTERS);
    setPage(1);
  }

  return (
    <div className="search-response">
      {response.is_fixture ? (
        <p className="fixture-banner" role="note">
          <strong>Test data:</strong> these results are invented, not real issues.
        </p>
      ) : null}
      {response.query_truncated ? (
        <p className="query-truncated" role="note">
          The query was shortened before searching.
        </p>
      ) : null}
      <RetrieverNote retriever={response.retriever} methodContext={methodContext} />
      {response.evidence_available === false ? (
        <p className="evidence-banner" role="note">
          Evidence was not available for these results. The issues may still have a resolution in
          their history.
        </p>
      ) : null}
      {noCheckedEvidence ? (
        <p className="evidence-not-evaluated" role="note">
          Resolution evidence has not been evaluated for this repository.
        </p>
      ) : null}

      {results.length === 0 ? (
        <div className="no-results">
          <p>No similar issues found. Try different words from the problem or error message.</p>
          <p>Include the exact error text, try fewer words, or choose another repository.</p>
        </div>
      ) : (
        <>
          <p className="filter-note">Filters apply to the 50 best results.</p>
          <fieldset className="filters" aria-label="Filter results">
            <legend className="sr-only">Filter results</legend>
            <div className="filter-field">
              <label htmlFor="filter-state">State</label>
              <select
                id="filter-state"
                value={filters.state}
                onChange={(event) => {
                  setFilters((current) => ({
                    ...current,
                    state: event.target.value as StateFilter,
                  }));
                  setPage(1);
                }}
              >
                <option value="ALL">
                  Any state ({countFor({ ...filters, state: "ALL" })})
                </option>
                <option value="OPEN">
                  Open ({countFor({ ...filters, state: "OPEN" })})
                </option>
                <option value="CLOSED">
                  Closed ({countFor({ ...filters, state: "CLOSED" })})
                </option>
              </select>
            </div>

            <div className="filter-field">
              <label htmlFor="filter-evidence">Evidence label</label>
              <select
                id="filter-evidence"
                value={filters.evidenceLabel}
                onChange={(event) => {
                  setFilters((current) => ({
                    ...current,
                    evidenceLabel: event.target.value,
                  }));
                  setPage(1);
                }}
              >
                <option value="">
                  Any evidence label ({countFor({ ...filters, evidenceLabel: "" })})
                </option>
                {evidenceLabels.map((label) => (
                  <option key={label} value={label}>
                    {LABEL_TEXT[label] ?? label} (
                    {countFor({ ...filters, evidenceLabel: label })})
                  </option>
                ))}
              </select>
            </div>

            <div className="filter-field">
              <label htmlFor="filter-issue-label">Issue label</label>
              <select
                id="filter-issue-label"
                value={filters.issueLabel}
                onChange={(event) => {
                  setFilters((current) => ({
                    ...current,
                    issueLabel: event.target.value,
                  }));
                  setPage(1);
                }}
              >
                <option value="">
                  Any issue label ({countFor({ ...filters, issueLabel: "" })})
                </option>
                {issueLabels.map((label) => (
                  <option key={label} value={label}>
                    {label} ({countFor({ ...filters, issueLabel: label })})
                  </option>
                ))}
              </select>
            </div>

            <div className="filter-field">
              <label htmlFor="filter-from">Created from</label>
              <input
                id="filter-from"
                type="date"
                value={filters.fromDate}
                onChange={(event) => {
                  setFilters((current) => ({
                    ...current,
                    fromDate: event.target.value,
                  }));
                  setPage(1);
                }}
              />
            </div>

            <div className="filter-field">
              <label htmlFor="filter-to">Created to</label>
              <input
                id="filter-to"
                type="date"
                value={filters.toDate}
                onChange={(event) => {
                  setFilters((current) => ({
                    ...current,
                    toDate: event.target.value,
                  }));
                  setPage(1);
                }}
              />
            </div>

            <div className="filter-field filter-actions">
              <button type="button" onClick={clearFilters} disabled={!hasActiveFilters(filters)}>
                Clear filters
              </button>
            </div>
          </fieldset>

          <div className="filter-summary">
            <p>
              Filters leave <strong>{filtered.length}</strong> of {results.length} results.
            </p>
            <p>Created from: {countFor({ ...filters, toDate: "" })} results.</p>
            <p>Created to: {countFor({ ...filters, fromDate: "" })} results.</p>
          </div>

          {filtered.length === 0 ? (
            <p className="no-results">
              No results match these filters. Use Clear filters above to show all loaded results
              again.
            </p>
          ) : (
            <>
              <ol className="results-list" start={pageStart + 1}>
                {visible.map((result) => (
                  <li key={`${result.issue.ref.node_id}-${result.rank}`}>
                    <ResultCard result={result} onOpenIssue={onOpenIssue} />
                  </li>
                ))}
              </ol>
              <nav className="pagination" aria-label="Result pages">
                <button
                  type="button"
                  onClick={() => setPage((current) => Math.max(1, current - 1))}
                  disabled={safePage <= 1}
                >
                  Previous page
                </button>
                <p aria-live="polite">
                  Page {safePage} of {pageCount} · Showing {pageStart + 1}–
                  {pageStart + visible.length} of {filtered.length}
                </p>
                <button
                  type="button"
                  onClick={() => setPage((current) => Math.min(pageCount, current + 1))}
                  disabled={safePage >= pageCount}
                >
                  Next page
                </button>
              </nav>
            </>
          )}
        </>
      )}
    </div>
  );
}
