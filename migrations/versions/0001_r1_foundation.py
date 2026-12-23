"""Create the five R1 application tables.

Revision ID: 0001_r1_foundation
Revises:
Create Date: 2026-12-23
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_r1_foundation"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "repository",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("node_id", sa.Text(), nullable=False),
        sa.Column("owner", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("last_successful_watermark", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("node_id", name="uq_repository_node_id"),
        sa.UniqueConstraint("owner", "name", name="uq_repository_owner_name"),
    )

    op.create_table(
        "sync_run",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("repository_id", sa.BigInteger(), nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "status",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'running'"),
        ),
        sa.Column("cursor", sa.Text(), nullable=True),
        sa.Column(
            "paging_complete",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("since_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("upstream_total_start", sa.Integer(), nullable=True),
        sa.Column("upstream_total_end", sa.Integer(), nullable=True),
        sa.Column(
            "inserted_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "updated_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "unchanged_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "retry_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "api_points_used",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "error_list",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.ForeignKeyConstraint(["repository_id"], ["repository.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint("mode IN ('full', 'incremental')", name="ck_sync_run_mode"),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'completed_with_errors', 'failed')",
            name="ck_sync_run_status",
        ),
        sa.CheckConstraint(
            "inserted_count >= 0 AND updated_count >= 0 AND unchanged_count >= 0",
            name="ck_sync_run_nonnegative_counts",
        ),
        sa.CheckConstraint(
            "retry_count >= 0 AND api_points_used >= 0",
            name="ck_sync_run_nonnegative_usage",
        ),
    )
    op.create_index(
        "ix_sync_run_repository_started",
        "sync_run",
        ["repository_id", "started_at"],
    )

    op.create_table(
        "issue",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("repository_id", sa.BigInteger(), nullable=False),
        sa.Column("node_id", sa.Text(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("body", sa.Text(), nullable=True),
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("state_reason", sa.Text(), nullable=True),
        sa.Column(
            "labels",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_edited_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("title_recovery", sa.Text(), nullable=False),
        sa.Column("body_recovery", sa.Text(), nullable=False),
        sa.Column("content_digest", sa.String(length=64), nullable=False),
        sa.Column(
            "upstream_status",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'present'"),
        ),
        sa.Column(
            "details_complete",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["repository_id"], ["repository.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("node_id", name="uq_issue_node_id"),
        sa.UniqueConstraint("repository_id", "number", name="uq_issue_repository_number"),
        sa.CheckConstraint(
            "title_recovery IN ('unchanged', 'recovered', 'incomplete', 'unavailable')",
            name="ck_issue_title_recovery",
        ),
        sa.CheckConstraint(
            "body_recovery IN ('unchanged', 'recovered', 'incomplete', 'unavailable')",
            name="ck_issue_body_recovery",
        ),
        sa.CheckConstraint(
            "upstream_status IN ('present', 'transferred', 'not_accessible')",
            name="ck_issue_upstream_status",
        ),
    )

    op.create_table(
        "issue_text_version",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("issue_id", sa.BigInteger(), nullable=False),
        sa.Column("field", sa.Text(), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("upstream_event_id", sa.Text(), nullable=True),
        sa.Column("is_gap", sa.Boolean(), nullable=False),
        sa.Column("version_key", sa.Text(), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["issue_id"], ["issue.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("issue_id", "field", "version_key", name="uq_issue_text_version_key"),
        sa.CheckConstraint("field IN ('title', 'body')", name="ck_issue_text_version_field"),
        sa.CheckConstraint(
            "source IN ('current', 'edit', 'rename')",
            name="ck_issue_text_version_source",
        ),
        sa.CheckConstraint(
            "(is_gap AND text IS NULL) OR (NOT is_gap AND text IS NOT NULL)",
            name="ck_issue_text_version_gap_text",
        ),
        sa.CheckConstraint("sequence >= 0", name="ck_issue_text_version_sequence"),
    )
    op.create_index(
        "ix_issue_text_version_lookup",
        "issue_text_version",
        ["issue_id", "field", "sequence"],
    )

    op.create_table(
        "duplicate_link",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("duplicate_issue_id", sa.BigInteger(), nullable=False),
        sa.Column("record_key", sa.Text(), nullable=False),
        sa.Column("canonical_node_id", sa.Text(), nullable=True),
        sa.Column("canonical_number", sa.Integer(), nullable=True),
        sa.Column("canonical_repository", sa.Text(), nullable=True),
        sa.Column("canonical_created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("target_kind", sa.Text(), nullable=False),
        sa.Column("target_typename", sa.Text(), nullable=True),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("evidence_event_id", sa.Text(), nullable=True),
        sa.Column("marked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("removed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("removed_event_id", sa.Text(), nullable=True),
        sa.Column("is_current", sa.Boolean(), nullable=False),
        sa.Column("marker_role", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["duplicate_issue_id"], ["issue.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("duplicate_issue_id", "record_key", name="uq_duplicate_link_record"),
        sa.CheckConstraint(
            "target_kind IN ('issue', 'missing', 'not_issue')",
            name="ck_duplicate_link_target_kind",
        ),
        sa.CheckConstraint(
            "source IN ('issue_duplicate_of', 'marked_as_duplicate_event', "
            "'unmarked_as_duplicate_event', 'closed_event_duplicate_of')",
            name="ck_duplicate_link_source",
        ),
        sa.CheckConstraint(
            "marker_role IN ('issue_author', 'other_user', 'bot', 'unknown')",
            name="ck_duplicate_link_marker_role",
        ),
    )
    op.create_index(
        "uq_duplicate_link_current",
        "duplicate_link",
        ["duplicate_issue_id"],
        unique=True,
        postgresql_where=sa.text("is_current"),
    )
    op.create_index(
        "ix_duplicate_link_canonical_node_id",
        "duplicate_link",
        ["canonical_node_id"],
    )


def downgrade() -> None:
    op.drop_table("duplicate_link")
    op.drop_table("issue_text_version")
    op.drop_table("issue")
    op.drop_table("sync_run")
    op.drop_table("repository")
    op.execute("DROP EXTENSION IF EXISTS vector")
