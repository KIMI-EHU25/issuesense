import { useEffect, useRef, useState } from "react";

import { fetchEvidence, fetchIssue } from "./api";
import type { IssueDetail, IssueEvidence } from "./contracts";
import ErrorNotice from "./ErrorNotice";
import EvidenceView from "./EvidenceView";
import IssueBody from "./IssueBody";
import { toUiError, type UiError } from "./errors";
import { formatDate, issueStateLabel } from "./format";
import InlineText from "./InlineText";
import { GitHubAnchor, isGitHubUrl } from "./urls";

type LoadState =
  | { readonly status: "loading" }
  | {
      readonly status: "ready";
      readonly detail: IssueDetail;
      readonly evidence: IssueEvidence | null;
      readonly evidenceError: UiError | null;
    }
  | { readonly status: "error"; readonly error: UiError };

type CopyState = "idle" | "copied" | "failed";

interface IssueViewProps {
  readonly repository: string;
  readonly number: number;
  readonly onBack: () => void;
}

function ReadyIssue({
  detail,
  evidence,
  evidenceError,
}: {
  readonly detail: IssueDetail;
  readonly evidence: IssueEvidence | null;
  readonly evidenceError: UiError | null;
}) {
  const summary = detail.summary;
  const labels = summary.labels ?? [];
  const [copyState, setCopyState] = useState<CopyState>("idle");
  const hasGitHubLink = isGitHubUrl(summary.url);

  async function copyGitHubLink() {
    if (!hasGitHubLink) {
      setCopyState("failed");
      return;
    }
    try {
      if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
        throw new Error("clipboard is not available");
      }
      await navigator.clipboard.writeText(summary.url);
      setCopyState("copied");
    } catch {
      setCopyState("failed");
    }
  }

  return (
    <>
      <p className="issue-meta issue-view-repository">
        {summary.ref.repository} #{summary.ref.number}
      </p>
      <h2 id="issue-view-title" className="issue-view-title">
        <GitHubAnchor url={summary.url}>
          <InlineText text={summary.title} />
        </GitHubAnchor>
      </h2>
      <p className="issue-meta">
        <span className={`state-label state-${summary.state.toLowerCase()}`}>
          {issueStateLabel(summary.state, summary.state_reason)}
        </span>
      </p>
      <p className="issue-meta">
        Created <time dateTime={summary.created_at}>{formatDate(summary.created_at)}</time>
        {summary.closed_at ? (
          <>
            {" · "}Closed <time dateTime={summary.closed_at}>{formatDate(summary.closed_at)}</time>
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

      <div className="issue-body-section">
        <h3 className="subsection-title">Body</h3>
        <IssueBody body={detail.body} />
        {detail.body_truncated ? (
          <p className="list-cut">Only part of the stored body text is available.</p>
        ) : null}
      </div>

      <div className="issue-links">
        <GitHubAnchor url={summary.url}>
          Open issue #{summary.ref.number} on GitHub
        </GitHubAnchor>
        <button
          type="button"
          className="copy-link-button"
          onClick={() => {
            void copyGitHubLink();
          }}
          disabled={!hasGitHubLink}
        >
          Copy GitHub link
        </button>
      </div>
      {copyState === "copied" ? (
        <p role="status" className="copy-status">
          Copied the GitHub link.
        </p>
      ) : null}
      {copyState === "failed" ? (
        <p role="status" className="copy-status copy-failed">
          Could not copy. Open the GitHub link and copy it from the address bar.
        </p>
      ) : null}

      <section className="issue-evidence" aria-label="Issue evidence">
        <h3 className="subsection-title">Evidence</h3>
        {evidence ? <EvidenceView evidence={evidence} /> : null}
        {evidenceError ? <ErrorNotice error={evidenceError} /> : null}
      </section>
    </>
  );
}

export default function IssueView({ repository, number, onBack }: IssueViewProps) {
  const [state, setState] = useState<LoadState>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  const viewRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    setState({ status: "loading" });
    void (async () => {
      try {
        const detail = await fetchIssue(repository, number);
        if (cancelled) {
          return;
        }
        let evidence: IssueEvidence | null = null;
        let evidenceError: UiError | null = null;
        try {
          evidence = await fetchEvidence(repository, number);
        } catch (error) {
          evidenceError = toUiError(error);
        }
        if (!cancelled) {
          setState({ status: "ready", detail, evidence, evidenceError });
        }
      } catch (error) {
        if (!cancelled) {
          setState({ status: "error", error: toUiError(error) });
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [repository, number, attempt]);

  useEffect(() => {
    const view = viewRef.current;
    if (view === null) {
      return;
    }
    if (typeof view.scrollIntoView === "function") {
      view.scrollIntoView({ block: "start" });
    }
    view.focus({ preventScroll: true });
  }, [repository, number]);

  return (
    <section ref={viewRef} className="issue-view" aria-label="Issue view" tabIndex={-1}>
      <div className="issue-view-top">
        <button type="button" className="back-button" onClick={onBack}>
          Back to search
        </button>
      </div>
      {state.status === "loading" ? <p role="status">Loading issue…</p> : null}
      {state.status === "error" ? (
        <ErrorNotice
          error={state.error}
          onRetry={() => setAttempt((value) => value + 1)}
        />
      ) : null}
      {state.status === "ready" ? (
        <ReadyIssue
          key={`${repository}/${number}`}
          detail={state.detail}
          evidence={state.evidence}
          evidenceError={state.evidenceError}
        />
      ) : null}
    </section>
  );
}
