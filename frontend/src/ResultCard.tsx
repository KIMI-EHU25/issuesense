import { useState } from "react";

import { fetchEvidence, fetchIssue } from "./api";
import type { IssueDetail, IssueEvidence, SearchResult } from "./contracts";
import ErrorNotice from "./ErrorNotice";
import EvidenceView from "./EvidenceView";
import { toUiError, type UiError } from "./errors";
import { formatDate, issueStateLabel } from "./format";
import { GitHubAnchor } from "./urls";

type DetailState =
  | { readonly status: "closed" }
  | { readonly status: "loading" }
  | {
      readonly status: "ready";
      readonly detail: IssueDetail;
      readonly evidence: IssueEvidence;
    }
  | { readonly status: "error"; readonly error: UiError };

function IssueDetailPanel({
  detail,
  evidence,
  number,
}: {
  readonly detail: IssueDetail;
  readonly evidence: IssueEvidence;
  readonly number: number;
}) {
  const summary = detail.summary;
  const labels = summary.labels ?? [];
  const body = detail.body;
  return (
    <section className="issue-detail" aria-label={`Issue detail for issue ${number}`}>
      <h4 className="detail-title">
        <GitHubAnchor url={summary.url}>{summary.title}</GitHubAnchor>
      </h4>
      <p className="issue-meta">
        <span>{summary.ref.repository}</span> <span>#{summary.ref.number}</span>{" "}
        <span>{issueStateLabel(summary.state, summary.state_reason)}</span>
      </p>
      <p className="issue-meta">
        Created <time dateTime={summary.created_at}>{formatDate(summary.created_at)}</time>
        {summary.closed_at ? (
          <>
            {" · "}Closed{" "}
            <time dateTime={summary.closed_at}>{formatDate(summary.closed_at)}</time>
          </>
        ) : null}
      </p>
      <p className="issue-meta">Labels: {labels.length > 0 ? labels.join(", ") : "None"}</p>
      {body ? (
        <pre className="issue-body" aria-label="Issue body">
          {body}
        </pre>
      ) : (
        <p className="issue-body-empty">No body text is stored for this issue.</p>
      )}
      {detail.body_truncated ? (
        <p className="list-cut">Only part of the stored body text is available.</p>
      ) : null}
      <p>
        <GitHubAnchor url={summary.url}>
          Open issue #{summary.ref.number} on GitHub
        </GitHubAnchor>
      </p>
      <EvidenceView evidence={evidence} />
    </section>
  );
}

export default function ResultCard({ result }: { readonly result: SearchResult }) {
  const issue = result.issue;
  const labels = issue.labels ?? [];
  const [detailState, setDetailState] = useState<DetailState>({ status: "closed" });
  const detailId = `issue-detail-${issue.ref.node_id}-${result.rank}`;
  const titleId = `issue-title-${issue.ref.node_id}-${result.rank}`;

  async function toggleDetail() {
    if (detailState.status === "ready") {
      setDetailState({ status: "closed" });
      return;
    }
    if (detailState.status === "loading") {
      return;
    }
    setDetailState({ status: "loading" });
    try {
      const [detail, evidence] = await Promise.all([
        fetchIssue(issue.ref.repository, issue.ref.number),
        fetchEvidence(issue.ref.repository, issue.ref.number),
      ]);
      setDetailState({ status: "ready", detail, evidence });
    } catch (error) {
      setDetailState({ status: "error", error: toUiError(error) });
    }
  }

  return (
    <article className="result-card" aria-labelledby={titleId}>
      <header className="result-header">
        <p className="rank">Rank {result.rank}</p>
        <h3 id={titleId} className="result-title">
          <GitHubAnchor url={issue.url}>{issue.title}</GitHubAnchor>
        </h3>
        <p className="issue-meta">
          <span>#{issue.ref.number}</span>{" "}
          <span>{issueStateLabel(issue.state, issue.state_reason)}</span>
        </p>
        <p className="issue-meta">
          Opened <time dateTime={issue.created_at}>{formatDate(issue.created_at)}</time>
          {issue.closed_at ? (
            <>
              {" · "}Closed{" "}
              <time dateTime={issue.closed_at}>{formatDate(issue.closed_at)}</time>
            </>
          ) : null}
        </p>
        {labels.length > 0 ? (
          <ul className="issue-labels" aria-label="Issue labels">
            {labels.map((label) => (
              <li key={label} className="issue-label">
                {label}
              </li>
            ))}
          </ul>
        ) : (
          <p className="issue-meta">Labels: None</p>
        )}
        <p>
          <GitHubAnchor url={issue.url}>
            Open issue #{issue.ref.number} on GitHub
          </GitHubAnchor>
        </p>
      </header>

      <EvidenceView evidence={result.evidence} />

      <div className="detail-controls">
        <button
          type="button"
          aria-expanded={detailState.status === "ready"}
          aria-controls={detailId}
          disabled={detailState.status === "loading"}
          onClick={() => {
            void toggleDetail();
          }}
        >
          {detailState.status === "ready"
            ? `Hide issue details for issue #${issue.ref.number}`
            : `Show issue details for issue #${issue.ref.number}`}
        </button>
        {detailState.status === "loading" ? (
          <p role="status">Loading issue details…</p>
        ) : null}
        <div id={detailId}>
          {detailState.status === "error" ? <ErrorNotice error={detailState.error} /> : null}
          {detailState.status === "ready" ? (
            <IssueDetailPanel
              detail={detailState.detail}
              evidence={detailState.evidence}
              number={issue.ref.number}
            />
          ) : null}
        </div>
      </div>
    </article>
  );
}
