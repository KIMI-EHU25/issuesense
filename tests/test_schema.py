from __future__ import annotations

from sqlalchemy import inspect
from sqlalchemy.engine import Engine

EXPECTED_COLUMNS = {
    "repository": {
        "id",
        "node_id",
        "owner",
        "name",
        "last_successful_watermark",
        "created_at",
        "updated_at",
    },
    "sync_run": {
        "id",
        "repository_id",
        "mode",
        "started_at",
        "finished_at",
        "status",
        "cursor",
        "paging_complete",
        "since_at",
        "upstream_total_start",
        "upstream_total_end",
        "inserted_count",
        "updated_count",
        "unchanged_count",
        "retry_count",
        "api_points_used",
        "error_list",
    },
    "issue": {
        "id",
        "repository_id",
        "node_id",
        "number",
        "title",
        "body",
        "state",
        "state_reason",
        "labels",
        "created_at",
        "updated_at",
        "closed_at",
        "last_edited_at",
        "url",
        "title_recovery",
        "body_recovery",
        "content_digest",
        "upstream_status",
        "details_complete",
        "last_seen_at",
    },
    "issue_text_version": {
        "id",
        "issue_id",
        "field",
        "valid_from",
        "text",
        "source",
        "upstream_event_id",
        "is_gap",
        "version_key",
        "sequence",
    },
    "duplicate_link": {
        "id",
        "duplicate_issue_id",
        "record_key",
        "canonical_node_id",
        "canonical_number",
        "canonical_repository",
        "canonical_created_at",
        "target_kind",
        "target_typename",
        "source",
        "evidence_event_id",
        "marked_at",
        "removed_at",
        "removed_event_id",
        "is_current",
        "marker_role",
    },
}


def test_exactly_five_domain_tables_and_no_structured_identity_columns(
    db_engine: Engine,
) -> None:
    inspector = inspect(db_engine)
    tables = set(inspector.get_table_names()) - {"alembic_version"}
    assert tables == set(EXPECTED_COLUMNS)
    columns = {
        table: {column["name"] for column in inspector.get_columns(table)} for table in tables
    }
    assert columns == EXPECTED_COLUMNS
    forbidden = {
        "author",
        "author_login",
        "actor",
        "actor_login",
        "email",
        "avatar_url",
        "profile_url",
        "login",
        "username",
        "user_id",
    }
    for names in columns.values():
        assert names.isdisjoint(forbidden)
