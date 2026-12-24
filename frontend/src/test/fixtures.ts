import type {
  EvidenceItem,
  IssueEvidence,
  IssueSummary,
  RepositorySummary,
  SearchResponse,
  SearchResult,
} from "../contracts";

export const repository: RepositorySummary = {
  slug: "example/widgets",
  issue_count: 8,
  last_synced_at: null,
};

export const issueOne: IssueSummary = {
  ref: { node_id: "I_fixture_1", repository: "example/widgets", number: 1 },
  title: "Widget cache is not cleared",
  state: "CLOSED",
  state_reason: "COMPLETED",
  labels: ["bug", "cache"],
  created_at: "2025-01-01T00:00:00Z",
  closed_at: "2025-02-01T00:00:00Z",
  url: "https://github.com/example/widgets/issues/1",
};

export const issueTwo: IssueSummary = {
  ref: { node_id: "I_fixture_2", repository: "example/widgets", number: 2 },
  title: "Widget fails behind a proxy",
  state: "OPEN",
  state_reason: null,
  labels: ["question"],
  created_at: "2025-02-01T00:00:00Z",
  closed_at: null,
  url: "https://github.com/example/widgets/issues/2",
};

export const pullRequestItem: EvidenceItem = {
  category: "pull_request",
  source_url: "https://github.com/example/widgets/pull/11",
  pull_request: {
    node_id: "PR_fixture_11",
    repository: "example/widgets",
    number: 11,
    title: "Clear the widget cache on upgrade",
    state: "MERGED",
    merged_at: "2025-02-01T00:00:00Z",
    relation: "closing",
    same_repository: true,
    changed_files: [
      {
        path: "src/cache.rs",
        change_type: "MODIFIED",
        additions: 4,
        deletions: 1,
      },
    ],
    changed_files_total: 2,
  },
};

export const commentItem: EvidenceItem = {
  category: "comment",
  source_url: "https://github.com/example/widgets/issues/1#issuecomment-21",
  comment: {
    node_id: "IC_fixture_21",
    kind: "workaround",
    author_role: "member",
    is_issue_author: false,
    created_at: "2025-06-01T00:00:00Z",
    excerpt: "Set WIDGET_CACHE=always before starting the widget service.",
    excerpt_truncated: false,
    referenced_pull_requests: ["example/widgets#11"],
  },
};

export const duplicateItem: EvidenceItem = {
  category: "duplicate",
  source_url: "https://github.com/example/widgets/issues/5",
  duplicate: { repository: "example/widgets", number: 5 },
};

export const evidenceOne: IssueEvidence = {
  issue_node_id: "I_fixture_1",
  availability: "complete",
  labels: ["closed_by_merged_pr"],
  items: [pullRequestItem, commentItem, duplicateItem],
  items_total: 3,
  truncated: false,
  fetched_at: "2025-07-01T00:00:00Z",
  rules_version: "fixture",
};

export const evidenceNotFetched: IssueEvidence = {
  issue_node_id: "I_fixture_2",
  availability: "not_fetched",
  labels: ["not_checked"],
  items: [],
  items_total: 0,
  truncated: false,
  fetched_at: null,
  rules_version: "not-fetched",
};

export const searchResultOne: SearchResult = {
  rank: 1,
  issue: issueOne,
  evidence: evidenceOne,
};

export const searchResultTwo: SearchResult = {
  rank: 2,
  issue: issueTwo,
  evidence: evidenceNotFetched,
};

export function makeSearchResponse(
  overrides: Partial<SearchResponse> = {},
): SearchResponse {
  return {
    api_version: "v1",
    repository: "example/widgets",
    results: [searchResultOne, searchResultTwo],
    retriever: {
      requested: null,
      used: "bm25",
      index_id: "fixture-index",
      fallback_reason: null,
    },
    query_truncated: false,
    evidence_available: true,
    timing: { total_ms: 12.5, retrieval_ms: 10, evidence_ms: 1 },
    is_fixture: true,
    ...overrides,
  };
}

export const searchResponse = makeSearchResponse();

export function makeManyResults(count = 50): SearchResult[] {
  return Array.from({ length: count }, (_, index) => {
    const number = 1000 + index;
    const open = index % 2 === 1;
    const closedAt = open ? null : "2025-12-01T00:00:00Z";
    const createdAt =
      index < 25 ? "2024-06-15T00:00:00Z" : "2025-06-15T00:00:00Z";
    const issue: IssueSummary = {
      ref: { node_id: `I_many_${number}`, repository: "example/widgets", number },
      title: `Invented result ${index + 1}`,
      state: open ? "OPEN" : "CLOSED",
      state_reason: open ? null : "COMPLETED",
      labels: index % 2 === 0 ? ["bug"] : ["question"],
      created_at: createdAt,
      closed_at: closedAt,
      url: `https://github.com/example/widgets/issues/${number}`,
    };

    let evidence: IssueEvidence;
    if (index % 5 === 0) {
      evidence = {
        ...evidenceOne,
        issue_node_id: issue.ref.node_id,
        labels: ["documented_workaround"],
        items: [commentItem],
        items_total: 1,
      };
    } else if (index % 5 === 1) {
      evidence = {
        ...evidenceOne,
        issue_node_id: issue.ref.node_id,
        labels: ["documented_explanation"],
        items: [
          {
            ...commentItem,
            comment: commentItem.comment
              ? { ...commentItem.comment, kind: "explanation" }
              : null,
          },
        ],
        items_total: 1,
      };
    } else {
      evidence = {
        ...evidenceOne,
        issue_node_id: issue.ref.node_id,
        labels: open ? ["open_without_evidence"] : ["closed_without_verified_fix"],
        items: [],
        items_total: 0,
      };
    }

    return { rank: index + 1, issue, evidence };
  });
}
