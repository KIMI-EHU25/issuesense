"""Create the evidence and embedding tables.

Revision ID: 0002_evidence_embeddings
Revises: 0001_r1_foundation
Create Date: 2026-12-24
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.types import UserDefinedType

revision: str = "0002_evidence_embeddings"
down_revision: str | Sequence[str] | None = "0001_r1_foundation"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


class _Vector(UserDefinedType[Any]):
    cache_ok = True

    def get_col_spec(self, **_: Any) -> str:
        return "vector"


def upgrade() -> None:
    op.create_table(
        "pull_request",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("node_id", sa.Text(), nullable=False),
        sa.Column("repository_full_name", sa.Text(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("merged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("changed_file_count", sa.Integer(), nullable=True),
        sa.Column("files_complete", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("state IN ('OPEN', 'CLOSED', 'MERGED')", name="ck_pull_request_state"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("node_id", name="uq_pull_request_node_id"),
    )
    op.create_index(
        "ix_pull_request_repository_number", "pull_request", ["repository_full_name", "number"]
    )
    op.create_table(
        "changed_file",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("pull_request_id", sa.BigInteger(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("change_type", sa.Text(), nullable=False),
        sa.Column("additions", sa.Integer(), nullable=False),
        sa.Column("deletions", sa.Integer(), nullable=False),
        sa.CheckConstraint("additions >= 0 AND deletions >= 0", name="ck_changed_file_counts"),
        sa.ForeignKeyConstraint(["pull_request_id"], ["pull_request.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("pull_request_id", "path", name="uq_changed_file_path"),
    )
    op.create_table(
        "embedding_index",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("repository_id", sa.BigInteger(), nullable=False),
        sa.Column("index_key", sa.String(length=64), nullable=False),
        sa.Column("config", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("content_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("issue_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'building'"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("status IN ('building', 'ready')", name="ck_embedding_index_status"),
        sa.CheckConstraint("dimensions > 0 AND issue_count >= 0", name="ck_embedding_index_sizes"),
        sa.ForeignKeyConstraint(["repository_id"], ["repository.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("repository_id", "index_key", name="uq_embedding_index_key"),
    )
    op.create_table(
        "issue_comment",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("issue_id", sa.BigInteger(), nullable=False),
        sa.Column("node_id", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("author_association", sa.Text(), nullable=False),
        sa.Column("author_kind", sa.Text(), nullable=False),
        sa.Column("is_issue_author", sa.Boolean(), nullable=False),
        sa.Column("is_minimized", sa.Boolean(), nullable=False),
        sa.Column("minimized_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_edited_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "author_kind IN ('user', 'bot', 'deleted')", name="ck_issue_comment_author_kind"
        ),
        sa.ForeignKeyConstraint(["issue_id"], ["issue.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("node_id", name="uq_issue_comment_node_id"),
    )
    op.create_index("ix_issue_comment_issue_created", "issue_comment", ["issue_id", "created_at"])
    op.create_table(
        "issue_embedding",
        sa.Column("embedding_index_id", sa.BigInteger(), nullable=False),
        sa.Column("issue_id", sa.BigInteger(), nullable=False),
        sa.Column("text_digest", sa.String(length=64), nullable=False),
        sa.Column("embedding", _Vector(), nullable=False),
        sa.ForeignKeyConstraint(["embedding_index_id"], ["embedding_index.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["issue_id"], ["issue.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("embedding_index_id", "issue_id"),
    )
    op.create_index("ix_issue_embedding_issue", "issue_embedding", ["issue_id"])
    op.create_table(
        "issue_evidence_state",
        sa.Column("issue_id", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("issue_updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("comments_total", sa.Integer(), nullable=True),
        sa.Column("comments_stored", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("links_complete", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("last_closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_reopened_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_type", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "status IN ('complete', 'incomplete', 'failed')", name="ck_issue_evidence_state_status"
        ),
        sa.ForeignKeyConstraint(["issue_id"], ["issue.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("issue_id"),
    )
    op.create_table(
        "issue_pr_link",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("issue_id", sa.BigInteger(), nullable=False),
        sa.Column("pull_request_id", sa.BigInteger(), nullable=False),
        sa.Column("relation", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("source_key", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("manually_linked", sa.Boolean(), nullable=True),
        sa.Column("linked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "relation IN ('closing', 'mentioned')", name="ck_issue_pr_link_relation"
        ),
        sa.CheckConstraint(
            "source IN ('closing_reference', 'closed_event', 'closed_event_commit', "
            "'cross_reference', 'comment_text')",
            name="ck_issue_pr_link_source",
        ),
        sa.ForeignKeyConstraint(["issue_id"], ["issue.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["pull_request_id"], ["pull_request.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "issue_id", "pull_request_id", "source", "source_key", name="uq_issue_pr_link_source"
        ),
    )
    op.create_index("ix_issue_pr_link_pull_request", "issue_pr_link", ["pull_request_id"])


def downgrade() -> None:
    op.drop_index("ix_issue_pr_link_pull_request", table_name="issue_pr_link")
    op.drop_table("issue_pr_link")
    op.drop_table("issue_evidence_state")
    op.drop_index("ix_issue_embedding_issue", table_name="issue_embedding")
    op.drop_table("issue_embedding")
    op.drop_index("ix_issue_comment_issue_created", table_name="issue_comment")
    op.drop_table("issue_comment")
    op.drop_table("embedding_index")
    op.drop_table("changed_file")
    op.drop_index("ix_pull_request_repository_number", table_name="pull_request")
    op.drop_table("pull_request")
