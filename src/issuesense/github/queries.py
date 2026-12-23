"""GraphQL documents used by IssueSense.

The issue-level query intentionally selects the initial page of each nested
connection.  Longer edits, timeline, or label histories are fetched through
the dedicated follow-up documents.
"""

from __future__ import annotations

DUPLICATE_TARGET_FIELDS = """
__typename
... on Issue {
  id
  number
  createdAt
  repository { nameWithOwner }
}
"""

ISSUE_DETAILS_FRAGMENT = f"""
fragment IssueDetails on Issue {{
  __typename
  id
  number
  title
  body
  state
  stateReason
  createdAt
  updatedAt
  closedAt
  lastEditedAt
  url
  author {{ login }}
  labels(first: $labelPageSize) {{
    totalCount
    pageInfo {{ hasNextPage endCursor }}
    nodes {{ name }}
  }}
  duplicateOf {{ {DUPLICATE_TARGET_FIELDS} }}
  userContentEdits(first: $historyPageSize) {{
    totalCount
    pageInfo {{ hasNextPage endCursor }}
    nodes {{ id createdAt editedAt deletedAt diff }}
  }}
  timelineItems(
    first: $historyPageSize
    itemTypes: [
      RENAMED_TITLE_EVENT
      MARKED_AS_DUPLICATE_EVENT
      UNMARKED_AS_DUPLICATE_EVENT
      CLOSED_EVENT
      REOPENED_EVENT
      TRANSFERRED_EVENT
    ]
  ) {{
    totalCount
    pageInfo {{ hasNextPage endCursor }}
    nodes {{
      __typename
      ... on RenamedTitleEvent {{ id createdAt previousTitle currentTitle }}
      ... on MarkedAsDuplicateEvent {{
        id
        createdAt
        isCrossRepository
        actor {{ __typename login }}
        canonical {{ {DUPLICATE_TARGET_FIELDS} }}
      }}
      ... on UnmarkedAsDuplicateEvent {{
        id
        createdAt
        actor {{ __typename login }}
        canonical {{ {DUPLICATE_TARGET_FIELDS} }}
      }}
      ... on ClosedEvent {{
        id
        createdAt
        stateReason
        actor {{ __typename login }}
        duplicateOf {{ {DUPLICATE_TARGET_FIELDS} }}
      }}
      ... on ReopenedEvent {{ id createdAt }}
      ... on TransferredEvent {{ __typename }}
    }}
  }}
}}
"""

_ISSUE_PAGE_SELECTION = """
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    id
    nameWithOwner
    issues(
      first: $pageSize
      after: $cursor
      orderBy: {field: CREATED_AT, direction: ASC}
    ) {
      totalCount
      pageInfo { hasNextPage endCursor }
      edges { cursor node { ...IssueDetails } }
    }
  }
"""

ISSUE_PAGE_FULL_QUERY = (
    """
query IssuePageFull(
  $owner: String!
  $name: String!
  $cursor: String
  $pageSize: Int!
  $labelPageSize: Int!
  $historyPageSize: Int!
) {
"""
    + _ISSUE_PAGE_SELECTION
    + "}\n"
    + ISSUE_DETAILS_FRAGMENT
)

_ISSUE_PAGE_INCREMENTAL_SELECTION = """
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    id
    nameWithOwner
    issues(
      first: $pageSize
      after: $cursor
      orderBy: {field: UPDATED_AT, direction: ASC}
      filterBy: {since: $since}
    ) {
      totalCount
      pageInfo { hasNextPage endCursor }
      edges { cursor node { ...IssueDetails } }
    }
  }
"""

ISSUE_PAGE_INCREMENTAL_QUERY = (
    """
query IssuePageIncremental(
  $owner: String!
  $name: String!
  $cursor: String
  $pageSize: Int!
  $labelPageSize: Int!
  $historyPageSize: Int!
  $since: DateTime!
) {
"""
    + _ISSUE_PAGE_INCREMENTAL_SELECTION
    + "}\n"
    + ISSUE_DETAILS_FRAGMENT
)

ISSUE_ID_PAGE_FULL_QUERY = """
query IssueIdPageFull(
  $owner: String!
  $name: String!
  $cursor: String
  $pageSize: Int!
) {
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    id
    nameWithOwner
    issues(
      first: $pageSize
      after: $cursor
      orderBy: {field: CREATED_AT, direction: ASC}
    ) {
      totalCount
      pageInfo { hasNextPage endCursor }
      edges { cursor node { __typename id number } }
    }
  }
}
"""

ISSUE_ID_PAGE_INCREMENTAL_QUERY = """
query IssueIdPageIncremental(
  $owner: String!
  $name: String!
  $cursor: String
  $pageSize: Int!
  $since: DateTime!
) {
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    id
    nameWithOwner
    issues(
      first: $pageSize
      after: $cursor
      orderBy: {field: UPDATED_AT, direction: ASC}
      filterBy: {since: $since}
    ) {
      totalCount
      pageInfo { hasNextPage endCursor }
      edges { cursor node { __typename id number } }
    }
  }
}
"""

ISSUE_BY_NODE_QUERY = (
    """
query IssueByNode(
  $id: ID!
  $labelPageSize: Int!
  $historyPageSize: Int!
) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue { ...IssueDetails }
  }
}
"""
    + ISSUE_DETAILS_FRAGMENT
)

ISSUE_LABEL_PAGE_QUERY = """
query IssueLabelPage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      labels(first: $pageSize, after: $cursor) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { name }
      }
    }
  }
}
"""

ISSUE_EDIT_PAGE_QUERY = """
query IssueEditPage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      userContentEdits(first: $pageSize, after: $cursor) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { id createdAt editedAt deletedAt diff }
      }
    }
  }
}
"""

ISSUE_TIMELINE_PAGE_QUERY = """
query IssueTimelinePage($id: ID!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      timelineItems(
        first: $pageSize
        after: $cursor
        itemTypes: [
          RENAMED_TITLE_EVENT
          MARKED_AS_DUPLICATE_EVENT
          UNMARKED_AS_DUPLICATE_EVENT
          CLOSED_EVENT
          REOPENED_EVENT
          TRANSFERRED_EVENT
        ]
      ) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes {
          __typename
          ... on RenamedTitleEvent { id createdAt previousTitle currentTitle }
          ... on MarkedAsDuplicateEvent {
            id
            createdAt
            isCrossRepository
            actor { __typename login }
            canonical {
              __typename
              ... on Issue { id number createdAt repository { nameWithOwner } }
            }
          }
          ... on UnmarkedAsDuplicateEvent {
            id
            createdAt
            actor { __typename login }
            canonical {
              __typename
              ... on Issue { id number createdAt repository { nameWithOwner } }
            }
          }
          ... on ClosedEvent {
            id
            createdAt
            stateReason
            actor { __typename login }
            duplicateOf {
              __typename
              ... on Issue { id number createdAt repository { nameWithOwner } }
            }
          }
          ... on ReopenedEvent { id createdAt }
          ... on TransferredEvent { __typename }
        }
      }
    }
  }
}
"""

REPOSITORY_OVERVIEW_FULL_QUERY = """
query RepositoryOverviewFull($owner: String!, $name: String!) {
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    id
    nameWithOwner
    issues { totalCount }
  }
}
"""

REPOSITORY_OVERVIEW_INCREMENTAL_QUERY = """
query RepositoryOverviewIncremental($owner: String!, $name: String!, $since: DateTime!) {
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    id
    nameWithOwner
    issues(filterBy: {since: $since}) { totalCount }
  }
}
"""

NODE_LOOKUP_QUERY = """
query IssueNodeLookup($id: ID!) {
  rateLimit { cost remaining resetAt }
  node(id: $id) {
    __typename
    ... on Issue {
      id
      number
      repository { nameWithOwner }
    }
  }
}
"""
