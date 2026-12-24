import { describe, expect, it } from "vitest";

import type { CommentKind, EvidenceItem, IssueEvidence, ResolutionLabel } from "./contracts";
import { bestEvidenceLine } from "./evidenceSummary";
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

    expect(bestEvidenceLine(evidence)).toBe("PR example/widgets #11, merged");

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
    ).toMatch(/^Workaround from a project member: /);
    expect(
      bestEvidenceLine({
        ...evidence,
        labels: without("closed_by_merged_pr").filter(
          (label) =>
            label !== "fix_reported_by_team" && label !== "documented_workaround",
        ),
      }),
    ).toMatch(/^Explanation from a project member: /);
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
    ).toBe("Related PR example/widgets #11, merged");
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
