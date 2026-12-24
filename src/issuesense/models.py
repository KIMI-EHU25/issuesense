"""SQLAlchemy models for issues, resolution evidence and embeddings."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql.base import ischema_names
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import UserDefinedType


class Base(DeclarativeBase):
    pass


class Vector(UserDefinedType[Sequence[float]]):
    """A pgvector column without a fixed dimension; the index row states the dimension."""

    cache_ok = True

    def get_col_spec(self, **_: Any) -> str:
        return "vector"

    def bind_processor(self, dialect: Dialect) -> Callable[[Sequence[float] | None], str | None]:
        def process(value: Sequence[float] | None) -> str | None:
            return None if value is None else "[" + ",".join(repr(float(x)) for x in value) + "]"

        return process

    def result_processor(
        self, dialect: Dialect, coltype: object
    ) -> Callable[[str | None], tuple[float, ...] | None]:
        def process(value: str | None) -> tuple[float, ...] | None:
            return None if value is None else tuple(float(x) for x in value.strip("[]").split(","))

        return process


ischema_names["vector"] = Vector


class Repository(Base):
    __tablename__ = "repository"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    node_id: Mapped[str] = mapped_column(Text, nullable=False)
    owner: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    last_successful_watermark: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    __table_args__ = (
        UniqueConstraint("node_id", name="uq_repository_node_id"),
        UniqueConstraint("owner", "name", name="uq_repository_owner_name"),
    )


class SyncRun(Base):
    __tablename__ = "sync_run"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    repository_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("repository.id", ondelete="CASCADE"), nullable=False
    )
    mode: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'running'"))
    cursor: Mapped[str | None] = mapped_column(Text)
    paging_complete: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    since_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    upstream_total_start: Mapped[int | None] = mapped_column(Integer)
    upstream_total_end: Mapped[int | None] = mapped_column(Integer)
    inserted_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    updated_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    unchanged_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    api_points_used: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    error_list: Mapped[list[dict[str, object]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    __table_args__ = (
        CheckConstraint("mode IN ('full', 'incremental')", name="ck_sync_run_mode"),
        CheckConstraint(
            "status IN ('running', 'completed', 'completed_with_errors', 'failed')",
            name="ck_sync_run_status",
        ),
        CheckConstraint(
            "inserted_count >= 0 AND updated_count >= 0 AND unchanged_count >= 0",
            name="ck_sync_run_nonnegative_counts",
        ),
        CheckConstraint(
            "retry_count >= 0 AND api_points_used >= 0",
            name="ck_sync_run_nonnegative_usage",
        ),
        Index("ix_sync_run_repository_started", "repository_id", "started_at"),
    )


class Issue(Base):
    __tablename__ = "issue"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    repository_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("repository.id", ondelete="CASCADE"), nullable=False
    )
    node_id: Mapped[str] = mapped_column(Text, nullable=False)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str | None] = mapped_column(Text)
    state: Mapped[str] = mapped_column(Text, nullable=False)
    state_reason: Mapped[str | None] = mapped_column(Text)
    labels: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'::text[]")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    url: Mapped[str] = mapped_column(Text, nullable=False)
    title_recovery: Mapped[str] = mapped_column(Text, nullable=False)
    body_recovery: Mapped[str] = mapped_column(Text, nullable=False)
    content_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    upstream_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'present'")
    )
    details_complete: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    __table_args__ = (
        UniqueConstraint("node_id", name="uq_issue_node_id"),
        UniqueConstraint("repository_id", "number", name="uq_issue_repository_number"),
        CheckConstraint(
            "title_recovery IN ('unchanged', 'recovered', 'incomplete', 'unavailable')",
            name="ck_issue_title_recovery",
        ),
        CheckConstraint(
            "body_recovery IN ('unchanged', 'recovered', 'incomplete', 'unavailable')",
            name="ck_issue_body_recovery",
        ),
        CheckConstraint(
            "upstream_status IN ('present', 'transferred', 'not_accessible')",
            name="ck_issue_upstream_status",
        ),
    )


class IssueTextVersion(Base):
    __tablename__ = "issue_text_version"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    issue_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("issue.id", ondelete="CASCADE"), nullable=False
    )
    field: Mapped[str] = mapped_column(Text, nullable=False)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    text: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    upstream_event_id: Mapped[str | None] = mapped_column(Text)
    is_gap: Mapped[bool] = mapped_column(Boolean, nullable=False)
    version_key: Mapped[str] = mapped_column(Text, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    __table_args__ = (
        UniqueConstraint("issue_id", "field", "version_key", name="uq_issue_text_version_key"),
        CheckConstraint("field IN ('title', 'body')", name="ck_issue_text_version_field"),
        CheckConstraint(
            "source IN ('current', 'edit', 'rename')",
            name="ck_issue_text_version_source",
        ),
        CheckConstraint(
            "(is_gap AND text IS NULL) OR (NOT is_gap AND text IS NOT NULL)",
            name="ck_issue_text_version_gap_text",
        ),
        CheckConstraint("sequence >= 0", name="ck_issue_text_version_sequence"),
        Index(
            "ix_issue_text_version_lookup",
            "issue_id",
            "field",
            "sequence",
        ),
    )


class DuplicateLink(Base):
    __tablename__ = "duplicate_link"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    duplicate_issue_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("issue.id", ondelete="CASCADE"), nullable=False
    )
    record_key: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_node_id: Mapped[str | None] = mapped_column(Text)
    canonical_number: Mapped[int | None] = mapped_column(Integer)
    canonical_repository: Mapped[str | None] = mapped_column(Text)
    canonical_created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    target_kind: Mapped[str] = mapped_column(Text, nullable=False)
    target_typename: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_event_id: Mapped[str | None] = mapped_column(Text)
    marked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    removed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    removed_event_id: Mapped[str | None] = mapped_column(Text)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False)
    marker_role: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (
        UniqueConstraint("duplicate_issue_id", "record_key", name="uq_duplicate_link_record"),
        CheckConstraint(
            "target_kind IN ('issue', 'missing', 'not_issue')",
            name="ck_duplicate_link_target_kind",
        ),
        CheckConstraint(
            "source IN ('issue_duplicate_of', 'marked_as_duplicate_event', "
            "'unmarked_as_duplicate_event', 'closed_event_duplicate_of')",
            name="ck_duplicate_link_source",
        ),
        CheckConstraint(
            "marker_role IN ('issue_author', 'other_user', 'bot', 'unknown')",
            name="ck_duplicate_link_marker_role",
        ),
        Index(
            "uq_duplicate_link_current",
            "duplicate_issue_id",
            unique=True,
            postgresql_where=text("is_current"),
        ),
        Index("ix_duplicate_link_canonical_node_id", "canonical_node_id"),
    )


class PullRequest(Base):
    """A pull request linked from a stored issue; it may belong to another repository."""

    __tablename__ = "pull_request"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    node_id: Mapped[str] = mapped_column(Text, nullable=False)
    repository_full_name: Mapped[str] = mapped_column(Text, nullable=False)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    merged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    changed_file_count: Mapped[int | None] = mapped_column(Integer)
    files_complete: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    __table_args__ = (
        UniqueConstraint("node_id", name="uq_pull_request_node_id"),
        CheckConstraint("state IN ('OPEN', 'CLOSED', 'MERGED')", name="ck_pull_request_state"),
        Index("ix_pull_request_repository_number", "repository_full_name", "number"),
    )


class ChangedFile(Base):
    __tablename__ = "changed_file"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    pull_request_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("pull_request.id", ondelete="CASCADE"), nullable=False
    )
    path: Mapped[str] = mapped_column(Text, nullable=False)
    change_type: Mapped[str] = mapped_column(Text, nullable=False)
    additions: Mapped[int] = mapped_column(Integer, nullable=False)
    deletions: Mapped[int] = mapped_column(Integer, nullable=False)
    __table_args__ = (
        UniqueConstraint("pull_request_id", "path", name="uq_changed_file_path"),
        CheckConstraint("additions >= 0 AND deletions >= 0", name="ck_changed_file_counts"),
    )


class IssuePullRequestLink(Base):
    """One observed link. The same pair can have several rows, one per source."""

    __tablename__ = "issue_pr_link"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    issue_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("issue.id", ondelete="CASCADE"), nullable=False
    )
    pull_request_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("pull_request.id", ondelete="CASCADE"), nullable=False
    )
    relation: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    source_key: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text)
    manually_linked: Mapped[bool | None] = mapped_column(Boolean)
    linked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    __table_args__ = (
        UniqueConstraint(
            "issue_id", "pull_request_id", "source", "source_key", name="uq_issue_pr_link_source"
        ),
        CheckConstraint("relation IN ('closing', 'mentioned')", name="ck_issue_pr_link_relation"),
        CheckConstraint(
            "source IN ('closing_reference', 'closed_event', 'closed_event_commit', "
            "'cross_reference', 'comment_text')",
            name="ck_issue_pr_link_source",
        ),
        Index("ix_issue_pr_link_pull_request", "pull_request_id"),
    )


class IssueComment(Base):
    """A public comment. The author's name is never stored."""

    __tablename__ = "issue_comment"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    issue_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("issue.id", ondelete="CASCADE"), nullable=False
    )
    node_id: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    author_association: Mapped[str] = mapped_column(Text, nullable=False)
    author_kind: Mapped[str] = mapped_column(Text, nullable=False)
    is_issue_author: Mapped[bool] = mapped_column(Boolean, nullable=False)
    is_minimized: Mapped[bool] = mapped_column(Boolean, nullable=False)
    minimized_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    __table_args__ = (
        UniqueConstraint("node_id", name="uq_issue_comment_node_id"),
        CheckConstraint(
            "author_kind IN ('user', 'bot', 'deleted')", name="ck_issue_comment_author_kind"
        ),
        Index("ix_issue_comment_issue_created", "issue_id", "created_at"),
    )


class IssueEvidenceState(Base):
    """What was fetched for one issue. No row means that nothing was fetched yet."""

    __tablename__ = "issue_evidence_state"

    issue_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("issue.id", ondelete="CASCADE"), primary_key=True
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    issue_updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    comments_total: Mapped[int | None] = mapped_column(Integer)
    comments_stored: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    links_complete: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    last_closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_reopened_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_type: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (
        CheckConstraint(
            "status IN ('complete', 'incomplete', 'failed')", name="ck_issue_evidence_state_status"
        ),
    )


class EmbeddingIndex(Base):
    """One immutable set of vectors: model, revision, token budget and text preparation."""

    __tablename__ = "embedding_index"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    repository_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("repository.id", ondelete="CASCADE"), nullable=False
    )
    index_key: Mapped[str] = mapped_column(String(64), nullable=False)
    config: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_count: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'building'"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        UniqueConstraint("repository_id", "index_key", name="uq_embedding_index_key"),
        CheckConstraint("status IN ('building', 'ready')", name="ck_embedding_index_status"),
        CheckConstraint("dimensions > 0 AND issue_count >= 0", name="ck_embedding_index_sizes"),
    )


class IssueEmbedding(Base):
    """One vector per issue and index. Issues with empty text have no row."""

    __tablename__ = "issue_embedding"

    embedding_index_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("embedding_index.id", ondelete="CASCADE"), primary_key=True
    )
    issue_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("issue.id", ondelete="CASCADE"), primary_key=True
    )
    text_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[Sequence[float]] = mapped_column(Vector(), nullable=False)
    __table_args__ = (Index("ix_issue_embedding_issue", "issue_id"),)
