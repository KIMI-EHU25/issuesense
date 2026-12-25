import { describe, expect, it } from "vitest";

import type { CommentKind, EvidenceItem, IssueEvidence, ResolutionLabel } from "./contracts";
import {
  bestEvidenceLine,
  commentPreviewText,
  isStateOnlyEvidence,
  latestComment,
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

  it("chooses the newest comment by date, not by kind, role or item order", () => {
    const base = commentItem.comment;
    if (!base) {
      throw new Error("the comment fixture is missing");
    }
    const older: EvidenceItem = {
      ...commentItem,
      comment: {
        ...base,
        kind: "workaround",
        author_role: "member",
        created_at: "2025-01-01T00:00:00Z",
        excerpt: "Older text.",
      },
    };
    const newest: EvidenceItem = {
      ...commentItem,
      comment: {
        ...base,
        kind: "unclassified",
        author_role: "other",
        created_at: "2025-05-01T00:00:00Z",
        excerpt: "Newest text.",
      },
    };
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: ["closed_without_verified_fix"],
      items: [older, newest],
    };
    const chosen = latestComment(evidence);
    expect(chosen?.comment.excerpt).toBe("Newest text.");
    expect(chosen?.sourceUrl).toBe(commentItem.source_url);
  });

  it("breaks an equal-date tie like the server, whatever the order of the items", () => {
    const base = commentItem.comment;
    if (!base) {
      throw new Error("the comment fixture is missing");
    }
    const sameDate = "2025-05-01T00:00:00Z";
    const evidence: IssueEvidence = {
      ...evidenceOne,
      labels: ["closed_without_verified_fix"],
      items: [
        { ...commentItem, comment: { ...base, node_id: "C_b", created_at: sameDate } },
        { ...commentItem, comment: { ...base, node_id: "C_c", created_at: sameDate } },
        { ...commentItem, comment: { ...base, node_id: "C_a", created_at: sameDate } },
      ],
    };
    expect(latestComment(evidence)?.comment.node_id).toBe("C_c");
  });

  it("returns no latest comment when the evidence has no comment", () => {
    expect(latestComment({ ...evidenceOne, items: [pullRequestItem] })).toBeNull();
  });

  it("adds three dots only when the comment text is cut", () => {
    const base = commentItem.comment;
    if (!base) {
      throw new Error("the comment fixture is missing");
    }
    expect(commentPreviewText({ ...base, excerpt: "Short text." })).toBe("Short text.");
    expect(commentPreviewText({ ...base, excerpt: "Cut by provider", excerpt_truncated: true })).toBe(
      "Cut by provider...",
    );
    const long = commentPreviewText({ ...base, excerpt: "word ".repeat(60) });
    expect(long.endsWith("...")).toBe(true);
    expect(long.length).toBeLessThan(125);
  });

  it("allows the comment line only below a state-only line", () => {
    for (const label of ["reopened", "closed_without_verified_fix", "open_without_evidence"] as const) {
      expect(isStateOnlyEvidence({ ...evidenceOne, labels: [label] })).toBe(true);
    }
    for (const label of [
      "closed_by_merged_pr",
      "related_merged_pr",
      "duplicate",
      "documented_workaround",
      "declined",
      "not_checked",
    ] as const) {
      expect(isStateOnlyEvidence({ ...evidenceOne, labels: [label] })).toBe(false);
    }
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
