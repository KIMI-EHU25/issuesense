import { describe, expect, it } from "vitest";

import type { CommentKind, EvidenceItem, IssueEvidence, ResolutionLabel } from "./contracts";
import {
  bestEvidenceLine,
  commentPreviewLine,
  firstComment,
} from "./evidenceSummary";
import { commentItem, duplicateItem, evidenceOne, pullRequestItem } from "./test/fixtures";

function commentKind(kind: CommentKind): EvidenceItem {
  const comment = commentItem.comment;
  if (!comment) {
    throw new Error("the comment fixture is missing");
  }
  return { ...commentItem, comment: { ...comment, kind } };
}

const fixItem = commentKind("fix_reference");
const workaroundItem = commentKind("workaround");
const explanationItem = commentKind("explanation");
const declinedItem = commentKind("declined");
const mentionedPullRequest: EvidenceItem = {
  ...pullRequestItem,
  pull_request: pullRequestItem.pull_request
    ? { ...pullRequestItem.pull_request, relation: "mentioned" }
    : null,
};

const ALL_LABELS: ResolutionLabel[] = [
  "closed_by_merged_pr",
  "fix_reported_by_team",
  "documented_workaround",
  "documented_explanation",
  "declined",
  "duplicate",
  "related_merged_pr",
];

describe("best evidence one-liner", () => {
  it("uses the required order regardless of the labels array order", () => {
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: [...ALL_LABELS].reverse(),
      items: [pullRequestItem, fixItem, workaroundItem, explanationItem, declinedItem, duplicateItem],
      items_total: 6,
    };

    expect(bestEvidenceLine(evidence)).toBe("Closed by PR #11 (merged)");

    const without = (label: ResolutionLabel): ResolutionLabel[] =>
      ALL_LABELS.filter((candidate) => candidate !== label);

    expect(bestEvidenceLine({ ...evidence, labels: without("closed_by_merged_pr") })).toMatch(
      /^Project team points to a merged PR: /,
    );
    expect(
      bestEvidenceLine({
        ...evidence,
        labels: without("closed_by_merged_pr").filter(
          (label) => label !== "fix_reported_by_team",
        ),
      }),
    ).toMatch(/^Workaround from the project team: /);
    expect(
      bestEvidenceLine({
        ...evidence,
        labels: without("closed_by_merged_pr").filter(
          (label) =>
            label !== "fix_reported_by_team" && label !== "documented_workaround",
        ),
      }),
    ).toMatch(/^Explanation from the project team: /);
    expect(
      bestEvidenceLine({
        ...evidence,
        labels: without("closed_by_merged_pr").filter(
          (label) =>
            label !== "fix_reported_by_team" &&
            label !== "documented_workaround" &&
            label !== "documented_explanation",
        ),
      }),
    ).toMatch(/^Declined, with a reason: /);
    expect(
      bestEvidenceLine({
        ...evidence,
        labels: without("closed_by_merged_pr").filter(
          (label) =>
            label !== "fix_reported_by_team" &&
            label !== "documented_workaround" &&
            label !== "documented_explanation" &&
            label !== "declined",
        ),
      }),
    ).toBe("Duplicate of example/widgets #5");
    expect(
      bestEvidenceLine({
        ...evidence,
        labels: ["related_merged_pr"],
        items: [mentionedPullRequest],
      }),
    ).toBe("Related PR #11 (merged)");
  });

  it("names the repository only when the PR is from another repository", () => {
    const otherRepository = pullRequestItem.pull_request
      ? {
          ...pullRequestItem.pull_request,
          repository: "other/repo",
          number: 12,
          same_repository: false,
        }
      : null;
    const otherItem: EvidenceItem = {
      ...pullRequestItem,
      pull_request: otherRepository,
    };
    expect(
      bestEvidenceLine({
        ...evidenceOne,
        labels: ["closed_by_merged_pr"],
        items: [otherItem],
      }),
    ).toBe("Closed by PR other/repo #12 (merged)");
    expect(
      bestEvidenceLine({
        ...evidenceOne,
        labels: ["related_merged_pr"],
        items: [otherItem],
      }),
    ).toBe("Related PR other/repo #12 (merged)");
  });

  it("previews the first comment item in server order without classification words", () => {
    const firstCommentItem: EvidenceItem = {
      ...commentItem,
      comment: commentItem.comment
        ? {
            ...commentItem.comment,
            kind: "unclassified",
            author_role: "member",
            excerpt: "First useful text.",
          }
        : null,
    };
    const secondCommentItem: EvidenceItem = {
      ...commentItem,
      comment: commentItem.comment
        ? { ...commentItem.comment, excerpt: "Second text that must not be shown." }
        : null,
    };
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: ["closed_without_verified_fix"],
      items: [pullRequestItem, firstCommentItem, secondCommentItem],
      items_total: 3,
    };

    expect(firstComment(evidence)?.excerpt).toBe("First useful text.");
    const preview = commentPreviewLine(evidence) ?? "";
    expect(preview).toBe('Comment from the project team: "First useful text."');
    expect(preview.toLowerCase()).not.toMatch(/answer|solution|workaround|reason/);
  });

  it.each([
    [
      'Comment from the issue author: "Useful text."',
      { author_role: "contributor" as const, is_issue_author: true },
    ],
    [
      'Comment from a GitHub user: "Useful text."',
      { author_role: "other" as const, is_issue_author: false },
    ],
  ])("names who wrote the comment (%s)", (expected, changes) => {
    const comment = commentItem.comment;
    if (!comment) {
      throw new Error("the comment fixture is missing");
    }
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: ["closed_without_verified_fix"],
      items: [
        {
          ...commentItem,
          comment: { ...comment, ...changes, excerpt: "Useful text." },
        },
      ],
    };
    expect(commentPreviewLine(evidence)).toBe(expected);
  });

  it("has no preview when the evidence has no comment", () => {
    expect(commentPreviewLine({ ...evidenceOne, items: [pullRequestItem] })).toBeNull();
  });

  it("keeps the honest fallback labels exact", () => {
    expect(
      bestEvidenceLine({
        ...evidenceOne,
        labels: ["closed_without_verified_fix"],
        items: [],
      }),
    ).toBe("Closed without verified fix");
    expect(
      bestEvidenceLine({ ...evidenceOne, labels: ["open_without_evidence"], items: [] }),
    ).toBe("Open, no resolution evidence found");
    expect(bestEvidenceLine({ ...evidenceOne, labels: ["not_checked"], items: [] })).toBe(
      "Evidence not checked",
    );
  });

  it("shortens a long excerpt to its first words", () => {
    const longExcerpt = `Workaround: ${"word ".repeat(60)}`;
    const longComment: EvidenceItem = {
      ...commentItem,
      comment: commentItem.comment
        ? { ...commentItem.comment, kind: "workaround", excerpt: longExcerpt }
        : null,
    };
    const line = bestEvidenceLine({
      ...evidenceOne,
      labels: ["documented_workaround"],
      items: [longComment],
    });
    expect(line.length).toBeLessThan(220);
    expect(line.endsWith("…")).toBe(true);
  });

  it("calls an 'other' comment author a GitHub user", () => {
    const otherComment: EvidenceItem = {
      ...commentItem,
      comment: commentItem.comment
        ? { ...commentItem.comment, kind: "workaround", author_role: "other" }
        : null,
    };
    expect(
      bestEvidenceLine({
        ...evidenceOne,
        labels: ["documented_workaround"],
        items: [otherComment],
      }),
    ).toMatch(/^Workaround from a GitHub user: /);
  });
});
