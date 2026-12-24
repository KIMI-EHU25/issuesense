import { useState } from "react";

import type {
  CommentEvidence,
  DuplicateEvidence,
  EvidenceAvailability,
  EvidenceItem,
  IssueEvidence,
  PullRequestEvidence,
} from "./contracts";
import {
  authorRoleText,
  authorGroupLabel,
  commentKindLabel,
  formatDate,
  pullRequestStateLabel,
} from "./format";
import labelText from "./labels.json";
import { isGitHubUrl } from "./urls";

const LABEL_TEXT: Record<string, string> = labelText;
const SHOWN_CHANGED_FILES = 5;

function SourceLink({ url }: { readonly url: string }) {
  if (!isGitHubUrl(url)) {
    return (
      <span className="source-unavailable">
        Source link unavailable (not a github.com address).
      </span>
    );
  }
  return (
    <a className="source-link" href={url} target="_blank" rel="noopener noreferrer">
      View source on GitHub
    </a>
  );
}

function PullRequestDetail({ pullRequest }: { readonly pullRequest: PullRequestEvidence }) {
  const [showAllFiles, setShowAllFiles] = useState(false);
  const files = pullRequest.changed_files ?? [];
  const total = pullRequest.changed_files_total ?? files.length;
  const visibleFiles = showAllFiles ? files : files.slice(0, SHOWN_CHANGED_FILES);
  const hiddenFiles = Math.max(0, files.length - SHOWN_CHANGED_FILES);
  const relation = pullRequest.relation === "closing" ? "Closing link" : "Mentioned link";
  return (
    <div className="evidence-detail">
      <p className="evidence-heading">Pull request</p>
      <p className="evidence-title">{pullRequest.title}</p>
      <p className="evidence-meta">
        {pullRequest.repository} #{pullRequest.number} · {pullRequestStateLabel(pullRequest.state)}
      </p>
      <p className="evidence-meta">
        {relation}
        {pullRequest.same_repository ? "" : " (other repository)"}
      </p>
      {pullRequest.merged_at ? (
        <p className="evidence-meta">
          Merged <time dateTime={pullRequest.merged_at}>{formatDate(pullRequest.merged_at)}</time>
        </p>
      ) : null}
      {files.length > 0 ? (
        <>
          <ul className="changed-files" aria-label="Changed files">
            {visibleFiles.map((file) => (
              <li key={file.path}>
                <code>{file.path}</code> {file.change_type} (+{file.additions}/−{file.deletions})
              </li>
            ))}
          </ul>
          {hiddenFiles > 0 ? (
            <button
              type="button"
              className="more-files"
              aria-expanded={showAllFiles}
              onClick={() => setShowAllFiles((value) => !value)}
            >
              {showAllFiles ? "Show fewer files" : `and ${hiddenFiles} more files`}
            </button>
          ) : null}
        </>
      ) : null}
      {total > files.length ? (
        <p className="list-cut">
          Showing {files.length} of {total} changed files; the list was cut.
        </p>
      ) : null}
    </div>
  );
}

function CommentDetail({ comment }: { readonly comment: CommentEvidence }) {
  const references = comment.referenced_pull_requests ?? [];
  return (
    <div className="evidence-detail">
      <p className="evidence-heading">Comment</p>
      <p className="evidence-title">Kind: {commentKindLabel(comment.kind)}</p>
      <p className="evidence-meta">Role: {authorRoleText(comment.author_role)}</p>
      <p className="comment-author-class">
        Comment author: {authorGroupLabel(comment.author_role)}
      </p>
      {comment.is_issue_author ? (
        <p className="evidence-meta">Written by the issue author</p>
      ) : null}
      <p className="evidence-meta">
        Posted <time dateTime={comment.created_at}>{formatDate(comment.created_at)}</time>
      </p>
      <blockquote className="excerpt">{comment.excerpt}</blockquote>
      {comment.excerpt_truncated ? (
        <p className="list-cut">The quoted excerpt was cut by the evidence provider.</p>
      ) : null}
      {references.length > 0 ? (
        <p className="evidence-meta">References: {references.join(", ")}</p>
      ) : null}
    </div>
  );
}

function DuplicateDetail({ duplicate }: { readonly duplicate: DuplicateEvidence }) {
  let target = "another issue";
  if (duplicate.repository && duplicate.number) {
    target = `${duplicate.repository} #${duplicate.number}`;
  } else if (duplicate.number) {
    target = `issue #${duplicate.number}`;
  } else if (duplicate.repository) {
    target = duplicate.repository;
  }
  return (
    <div className="evidence-detail">
      <p className="evidence-heading">Duplicate link</p>
      <p className="evidence-title">Duplicate of {target}</p>
    </div>
  );
}

function EvidenceItemView({ item }: { readonly item: EvidenceItem }) {
  const category =
    item.category === "pull_request"
      ? "Pull request"
      : item.category === "comment"
        ? "Comment"
        : "Duplicate";
  return (
    <li className="evidence-item">
      <p className="sr-only">Evidence category: {category}</p>
      {item.pull_request ? <PullRequestDetail pullRequest={item.pull_request} /> : null}
      {item.comment ? <CommentDetail comment={item.comment} /> : null}
      {item.duplicate ? <DuplicateDetail duplicate={item.duplicate} /> : null}
      <SourceLink url={item.source_url} />
    </li>
  );
}

function availabilityText(availability: EvidenceAvailability): string {
  switch (availability) {
    case "complete":
      return "All linked pull requests and comments were read.";
    case "incomplete":
      return "Evidence incomplete — some sources could not be fetched.";
    case "failed":
      return "Evidence could not be fetched.";
    case "not_fetched":
      return "Evidence not checked";
  }
}

export default function EvidenceView({
  evidence,
  showAvailability = true,
}: {
  readonly evidence: IssueEvidence;
  readonly showAvailability?: boolean;
}) {
  const items = evidence.items ?? [];
  const total = evidence.items_total ?? items.length;
  const labels = (evidence.labels ?? []).filter(
    (label) => !(label === "not_checked" && evidence.availability === "not_fetched"),
  );
  return (
    <div className="evidence">
      <ul className="resolution-labels" aria-label="Resolution labels">
        {labels.map((label) => (
          <li key={label} className={`resolution-label resolution-${label}`}>
            {LABEL_TEXT[label] ?? label}
          </li>
        ))}
      </ul>
      {showAvailability ? (
        <p className={`availability availability-${evidence.availability}`}>
          {availabilityText(evidence.availability)}
        </p>
      ) : null}
      {evidence.availability === "not_fetched" ? (
        <p className="evidence-note">
          Evidence has not been fetched for this issue. Its history may still contain a resolution.
        </p>
      ) : null}
      {items.length > 0 ? (
        <ol className="evidence-items" aria-label="Evidence items">
          {items.map((item, index) => (
            <EvidenceItemView key={`${item.category}-${item.source_url}-${index}`} item={item} />
          ))}
        </ol>
      ) : null}
      {evidence.truncated || total > items.length ? (
        <p className="list-cut" role="note">
          Showing {items.length} of {total} evidence items; the list was cut.
        </p>
      ) : null}
    </div>
  );
}
