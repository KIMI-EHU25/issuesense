import type { RetrieverUse, SearchResponse } from "./contracts";
import ResultCard from "./ResultCard";

function RetrieverNote({ retriever }: { readonly retriever: RetrieverUse }) {
  const requested = retriever.requested ?? null;
  return (
    <div className="retriever-note">
      <p>
        Retriever used: <strong>{retriever.used}</strong>
      </p>
      {requested && requested !== retriever.used ? (
        <p>Requested retriever: {requested}</p>
      ) : null}
      {retriever.fallback_reason ? (
        <p>
          Fallback: the configured default was unavailable ({retriever.fallback_reason}), so{" "}
          {retriever.used} was used instead.
        </p>
      ) : null}
    </div>
  );
}

export default function SearchResults({ response }: { readonly response: SearchResponse }) {
  const results = response.results ?? [];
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
      <RetrieverNote retriever={response.retriever} />
      {response.evidence_available === false ? (
        <p className="evidence-banner" role="note">
          Evidence was not available for these results. The issues may still have a resolution in
          their history.
        </p>
      ) : null}
      {results.length === 0 ? (
        <p className="no-results">
          No similar issues found. Try different words from the problem or error message.
        </p>
      ) : (
        <ol className="results-list">
          {results.map((result) => (
            <li key={`${result.issue.ref.node_id}-${result.rank}`}>
              <ResultCard result={result} />
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
