import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import EvidenceView from "./EvidenceView";
import type {
  ChangedFileRef,
  EvidenceAvailability,
  EvidenceItem,
  IssueEvidence,
} from "./contracts";
import {
  commentItem,
  evidenceOne,
  pullRequestItem,
} from "./test/fixtures";

function renderEvidence(evidence: IssueEvidence) {
  return render(<EvidenceView evidence={evidence} />);
}

describe("evidence availability states", () => {
  const cases: Array<[EvidenceAvailability, string]> = [
    ["complete", "All linked pull requests and comments were read."],
    ["incomplete", "Evidence incomplete — some sources could not be fetched."],
    ["failed", "Evidence could not be fetched."],
    ["not_fetched", "Evidence not checked"],
  ];

  it.each(cases)("states %s honestly", (availability, expected) => {
    const evidence: IssueEvidence = {
      ...evidenceOne,
      availability,
      labels: availability === "not_fetched" ? ["not_checked"] : ["closed_by_merged_pr"],
    };
    const { container } = renderEvidence(evidence);
    expect(screen.getAllByText(expected).length).toBeGreaterThan(0);
    expect(container.querySelector("p.availability")).toHaveTextContent(expected);
    expect(container.textContent ?? "").not.toMatch(/\bFixed\b/);
  });

  it("shows 'Evidence not checked' once for a not-fetched issue", () => {
    const { container } = renderEvidence({
      ...evidenceOne,
      availability: "not_fetched",
      labels: ["not_checked"],
      items: [],
      items_total: 0,
    });

    expect(screen.getAllByText("Evidence not checked")).toHaveLength(1);
    expect(container.querySelector(".resolution-not_checked")).toBeNull();
  });

  it("does not suggest that not-fetched evidence means no solution exists", () => {
    const evidence: IssueEvidence = {
      ...evidenceOne,
      availability: "not_fetched",
      labels: ["not_checked"],
      items: [],
      items_total: 0,
    };
    const { container } = renderEvidence(evidence);
    expect(container.textContent ?? "").not.toMatch(/no solution/i);
    expect(screen.getByText(/has not been fetched for this issue/)).toBeInTheDocument();
  });
});

describe("evidence items", () => {
  it("shows pull request repository, number and all three states", () => {
    const states: Array<["MERGED" | "CLOSED" | "OPEN", string]> = [
      ["MERGED", "Merged"],
      ["CLOSED", "Closed without merge"],
      ["OPEN", "Open"],
    ];
    const items: EvidenceItem[] = states.map(([state]) => ({
      ...pullRequestItem,
      pull_request: pullRequestItem.pull_request
        ? { ...pullRequestItem.pull_request, state }
        : null,
    }));
    renderEvidence({ ...evidenceOne, items, items_total: items.length });

    for (const [, label] of states) {
      expect(screen.getByText(`example/widgets #11 · ${label}`)).toBeInTheDocument();
    }
    expect(screen.getAllByText("Closing link")).toHaveLength(3);
    expect(screen.getAllByText("Showing 1 of 2 changed files; the list was cut.")).toHaveLength(3);
  });

  it("shows one comment byline, excerpt and source link", () => {
    renderEvidence({
      ...evidenceOne,
      items: [commentItem],
      items_total: 1,
    });

    const byline = screen.getByText(/^Comment · GitHub role: member ·/);
    expect(byline).toBeInTheDocument();
    expect(byline).toHaveTextContent("2025-06-01");
    expect(screen.queryByText(/Kind:/)).toBeNull();
    expect(screen.queryByText(/^Role:/)).toBeNull();
    expect(screen.queryByText(/Comment author:/)).toBeNull();
    expect(screen.queryByText(/project team/i)).toBeNull();
    expect(
      screen.getByText("Set WIDGET_CACHE=always before starting the widget service."),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "View source on GitHub" })).toHaveAttribute(
      "href",
      "https://github.com/example/widgets/issues/1#issuecomment-21",
    );
  });

  it("shows the 'other' role as a GitHub user in the same one byline", () => {
    const baseComment = commentItem.comment;
    expect(baseComment).not.toBeUndefined();
    const otherItem: EvidenceItem = {
      ...commentItem,
      comment: baseComment ? { ...baseComment, author_role: "other" } : null,
    };
    renderEvidence({ ...evidenceOne, items: [otherItem], items_total: 1 });

    expect(
      screen.getByText(/^Comment · GitHub role: other ·/),
    ).toBeInTheDocument();
    expect(screen.queryByText(/^Role:/)).toBeNull();
    expect(screen.queryByText(/project team/i)).toBeNull();
  });

  it("shows the first five changed files and opens the full list from 'and N more files'", () => {
    const files: ChangedFileRef[] = Array.from({ length: 100 }, (_, index) => ({
      path: `src/file-${String(index).padStart(3, "0")}.rs`,
      change_type: "MODIFIED",
      additions: 1,
      deletions: 1,
    }));
    const bigPullRequest: EvidenceItem = {
      ...pullRequestItem,
      pull_request: pullRequestItem.pull_request
        ? { ...pullRequestItem.pull_request, changed_files: files, changed_files_total: 100 }
        : null,
    };
    renderEvidence({ ...evidenceOne, items: [bigPullRequest], items_total: 1 });

    const list = screen.getByRole("list", { name: "Changed files" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(5);
    expect(screen.getByText("src/file-000.rs")).toBeInTheDocument();
    expect(screen.queryByText("src/file-005.rs")).toBeNull();
    expect(screen.queryByText(/changed files; the list was cut/)).toBeNull();

    const more = screen.getByRole("button", { name: "and 95 more files" });
    expect(more).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(more);

    expect(within(list).getAllByRole("listitem")).toHaveLength(100);
    expect(screen.getByText("src/file-099.rs")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Show fewer files" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
  });

  it("shows when an evidence list or an excerpt was cut", () => {
    const truncated: IssueEvidence = {
      ...evidenceOne,
      truncated: true,
      items_total: 7,
      items: [
        commentItem,
        {
          ...commentItem,
          comment: commentItem.comment
            ? { ...commentItem.comment, excerpt_truncated: true }
            : null,
        },
      ],
    };
    renderEvidence(truncated);

    expect(
      screen.getByText("Showing 2 of 7 evidence items; the list was cut."),
    ).toBeInTheDocument();
    expect(
      screen.getByText("The quoted excerpt was cut by the evidence provider."),
    ).toBeInTheDocument();
  });

  it("renders resolution labels with wording from the shared label file", () => {
    renderEvidence({
      ...evidenceOne,
      labels: ["documented_workaround", "not_checked"],
    });
    expect(screen.getByText("Documented workaround")).toBeInTheDocument();
    expect(screen.getByText("Evidence not checked")).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Resolution labels" })).toBeInTheDocument();
  });
});
