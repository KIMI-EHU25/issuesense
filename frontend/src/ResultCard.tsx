import { useState } from "react";

import type { SearchResult } from "./contracts";
import EvidenceView from "./EvidenceView";
import {
  bestEvidenceLine,
  commentPreviewText,
  isStateOnlyEvidence,
  latestComment,
} from "./evidenceSummary";
import { formatDate, issueStateLabel } from "./format";
import InlineText from "./InlineText";
import { GitHubAnchor } from "./urls";

interface ResultCardProps {
  readonly result: SearchResult;
  readonly onOpenIssue: (repository: string, number: number) => void;
}

export default function ResultCard({ result, onOpenIssue }: ResultCardProps) {
  const issue = result.issue;
  const labels = issue.labels ?? [];
  const [expanded, setExpanded] = useState(false);
  const detailId = `issue-detail-${issue.ref.node_id}-${result.rank}`;
  const titleId = `issue-title-${issue.ref.node_id}-${result.rank}`;
  const evidenceLine = bestEvidenceLine(result.evidence);
  const commentPreview = isStateOnlyEvidence(result.evidence)
    ? latestComment(result.evidence)
    : null;
  const commentLabel =
    result.evidence.availability === "complete" ? "Latest comment" : "Recent comment";

  return (
    <article className={`result-card${expanded ? " expanded" : ""}`} aria-labelledby={titleId}>
      <header className="result-header">
        <p className="result-topline">
          <span className="rank">Rank {result.rank}</span>
          <span className={`state-label state-${issue.state.toLowerCase()}`}>
            {issueStateLabel(issue.state, issue.state_reason)}
          </span>
          <span className="result-date">
            Opened <time dateTime={issue.created_at}>{formatDate(issue.created_at)}</time>
          </span>
        </p>
        <h3 id={titleId} className="result-title">
          <GitHubAnchor url={issue.url}>
            <InlineText text={issue.title} />
          </GitHubAnchor>
        </h3>
        <div className="best-evidence-lines">
          <p className="best-evidence">{evidenceLine}</p>
          {commentPreview ? (
            <p className="comment-preview">
              {commentLabel}
              {" · "}
              <time dateTime={commentPreview.comment.created_at}>
                {formatDate(commentPreview.comment.created_at)}
              </time>
              {" · "}
              {'"'}
              <InlineText text={commentPreviewText(commentPreview.comment)} />
              {'"'}
              {" · "}
              <GitHubAnchor url={commentPreview.sourceUrl}>View on GitHub</GitHubAnchor>
            </p>
          ) : null}
        </div>
        <div className="result-actions">
          <button
            type="button"
            className="details-button"
            aria-label={
              expanded
                ? `Hide issue details for issue #${issue.ref.number}`
                : `Show issue details for issue #${issue.ref.number}`
            }
            aria-expanded={expanded}
            aria-controls={detailId}
            onClick={() => setExpanded((value) => !value)}
          >
            {expanded ? "Hide details" : "Details"}
          </button>
          <button
            type="button"
            className="issue-view-button"
            aria-label={`Open issue view for issue #${issue.ref.number}`}
            onClick={() => onOpenIssue(issue.ref.repository, issue.ref.number)}
          >
            Issue view
          </button>
        </div>
      </header>

      <div id={detailId}>
        {expanded ? (
          <div className="result-details">
            <p className="issue-meta">
              <span>{issue.ref.repository}</span> <span>#{issue.ref.number}</span>
            </p>
            <p className="issue-meta">
              Created <time dateTime={issue.created_at}>{formatDate(issue.created_at)}</time>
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
            <EvidenceView
              evidence={result.evidence}
              showAvailability={result.evidence.availability !== "not_fetched"}
            />
          </div>
        ) : null}
      </div>
    </article>
  );
}
