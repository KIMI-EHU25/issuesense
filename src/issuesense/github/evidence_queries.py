"""GraphQL documents for resolution-evidence fetch.

Only field names and page cursors cross this boundary.  Author logins are not
requested: the fetch only needs the author's node ID for an in-memory
comparison and the actor's type name for the bot/user/deleted distinction.
"""

from __future__ import annotations

EVIDENCE_PR_FRAGMENT = """
fragment EvidencePR on PullRequest {
  __typename
  id
  number
  title
  state
  createdAt
  closedAt
  mergedAt
  url
  repository { nameWithOwner }
}
"""

EVIDENCE_COMMENT_FRAGMENT = """
fragment EvidenceComment on IssueComment {
  __typename
  id
  url
  body
  authorAssociation
  author {
    __typename
    ... on User { id }
    ... on Bot { id }
    ... on Organization { id }
    ... on Mannequin { id }
    ... on EnterpriseUserAccount { id }
  }
  isMinimized
  minimizedReason
  createdAt
  lastEditedAt
}
"""

EVIDENCE_TIMELINE_FRAGMENT = """
fragment EvidenceTimeline on IssueTimelineItem {
  __typename
  ... on ClosedEvent {
    id
    createdAt
    stateReason
    closer {
      __typename
      ... on PullRequest { ...EvidencePR }
      ... on Commit { id oid }
    }
  }
  ... on ReopenedEvent { id createdAt }
}
"""

EVIDENCE_XREF_FRAGMENT = """
fragment EvidenceXref on IssueTimelineItem {
  __typename
  ... on CrossReferencedEvent {
    id
    createdAt
    source {
      __typename
      ... on PullRequest { ...EvidencePR }
    }
  }
}
"""

EVIDENCE_PAGE_INFO = "pageInfo { hasNextPage endCursor }"

EVIDENCE_ISSUE_BATCH_QUERY = (
    """
query EvidenceIssueBatch(
  $ids: [ID!]!
  $commentFirst: Int!
  $closingFirst: Int!
  $autoFirst: Int!
  $timelineFirst: Int!
  $xrefFirst: Int!
) {
  rateLimit { cost remaining resetAt }
  nodes(ids: $ids) {
    __typename
    ... on Issue {
      id
      number
      url
      state
      stateReason
      updatedAt
      author {
        __typename
        ... on User { id }
        ... on Bot { id }
        ... on Organization { id }
        ... on Mannequin { id }
        ... on EnterpriseUserAccount { id }
      }
      comments(first: $commentFirst) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidenceComment }
      }
      closingAll: closedByPullRequestsReferences(
        first: $closingFirst
        includeClosedPrs: true
      ) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidencePR }
      }
      closingAuto: closedByPullRequestsReferences(
        first: $autoFirst
        excludeUserLinked: true
      ) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidencePR }
      }
      timeline: timelineItems(
        first: $timelineFirst
        itemTypes: [CLOSED_EVENT, REOPENED_EVENT]
      ) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidenceTimeline }
      }
      crossReferences: timelineItems(
        first: $xrefFirst
        itemTypes: [CROSS_REFERENCED_EVENT]
      ) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidenceXref }
      }
    }
  }
}
"""
    + EVIDENCE_PR_FRAGMENT
    + EVIDENCE_COMMENT_FRAGMENT
    + EVIDENCE_TIMELINE_FRAGMENT
    + EVIDENCE_XREF_FRAGMENT
)

EVIDENCE_COMMENT_PAGE_QUERY = (
    """
query EvidenceCommentPage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      author {
        __typename
        ... on User { id }
        ... on Bot { id }
        ... on Organization { id }
        ... on Mannequin { id }
        ... on EnterpriseUserAccount { id }
      }
      comments(first: $pageSize, after: $cursor) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidenceComment }
      }
    }
  }
}
"""
    + EVIDENCE_COMMENT_FRAGMENT
)

EVIDENCE_CLOSING_PAGE_QUERY = (
    """
query EvidenceClosingPage(
  $id: ID!
  $cursor: String
  $pageSize: Int!
  $includeClosedPrs: Boolean!
  $excludeUserLinked: Boolean!
) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      closedByPullRequestsReferences(
        first: $pageSize
        after: $cursor
        includeClosedPrs: $includeClosedPrs
        excludeUserLinked: $excludeUserLinked
      ) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidencePR }
      }
    }
  }
}
"""
    + EVIDENCE_PR_FRAGMENT
)

EVIDENCE_TIMELINE_PAGE_QUERY = (
    """
query EvidenceTimelinePage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      timelineItems(
        first: $pageSize
        after: $cursor
        itemTypes: [CLOSED_EVENT, REOPENED_EVENT]
      ) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidenceTimeline }
      }
    }
  }
}
"""
    + EVIDENCE_PR_FRAGMENT
    + EVIDENCE_TIMELINE_FRAGMENT
)

EVIDENCE_XREF_PAGE_QUERY = (
    """
query EvidenceXrefPage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      timelineItems(
        first: $pageSize
        after: $cursor
        itemTypes: [CROSS_REFERENCED_EVENT]
      ) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidenceXref }
      }
    }
  }
}
"""
    + EVIDENCE_PR_FRAGMENT
    + EVIDENCE_XREF_FRAGMENT
)

EVIDENCE_COMMIT_PRS_QUERY = (
    """
query EvidenceCommitPullRequests($ids: [ID!]!, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  nodes(ids: $ids) {
    __typename
    ... on Commit {
      id
      associatedPullRequests(first: $pageSize) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidencePR }
      }
    }
  }
}
"""
    + EVIDENCE_PR_FRAGMENT
)

EVIDENCE_COMMIT_PRS_PAGE_QUERY = (
    """
query EvidenceCommitPullRequestsPage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Commit {
      associatedPullRequests(first: $pageSize, after: $cursor) {
        totalCount
        """
    + EVIDENCE_PAGE_INFO
    + """
        nodes { ...EvidencePR }
      }
    }
  }
}
"""
    + EVIDENCE_PR_FRAGMENT
)

EVIDENCE_PR_FILES_QUERY = """
query EvidencePullRequestFiles($ids: [ID!]!, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  nodes(ids: $ids) {
    __typename
    ... on PullRequest {
      id
      files(first: $pageSize) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { path additions deletions changeType }
      }
    }
  }
}
"""

EVIDENCE_PR_FILES_PAGE_QUERY = """
query EvidencePullRequestFilesPage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on PullRequest {
      files(first: $pageSize, after: $cursor) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { path additions deletions changeType }
      }
    }
  }
}
"""


def evidence_pr_lookup_query(number_aliases: list[tuple[str, int]]) -> str:
    """Build a lookup for pull requests by repository number within one repo."""

    aliases = "\n".join(
        f"  {alias}: issueOrPullRequest(number: {number}) {{ __typename "
        "... on PullRequest { ...EvidencePR } }"
        for alias, number in number_aliases
    )
    return (
        "query EvidencePullRequestLookup($owner: String!, $name: String!) {\n"
        "  rateLimit { cost remaining resetAt }\n"
        "  repository(owner: $owner, name: $name) {\n"
        f"{aliases}\n"
        "  }\n"
        "}\n" + EVIDENCE_PR_FRAGMENT
    )
