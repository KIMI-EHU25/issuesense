from __future__ import annotations

from alembic import command
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from issuesense.config import Settings
from tests.conftest import alembic_config

EXPECTED_TABLES = {
    "repository",
    "sync_run",
    "issue",
    "issue_text_version",
    "duplicate_link",
    "pull_request",
    "changed_file",
    "issue_pr_link",
    "issue_comment",
    "issue_evidence_state",
    "embedding_index",
    "issue_embedding",
}


def _application_tables(engine: Engine) -> set[str]:
    return set(inspect(engine).get_table_names()) - {"alembic_version"}


def test_t14_migrations_up_and_down_on_an_empty_database(
    db_engine: Engine,
    test_settings: Settings,
) -> None:
    config = alembic_config(test_settings.test_database_url)
    command.downgrade(config, "base")
    assert _application_tables(db_engine) == set()

    command.upgrade(config, "head")
    assert _application_tables(db_engine) == EXPECTED_TABLES
    with db_engine.connect() as connection:
        version: object = connection.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one()
    assert isinstance(version, str) and version

    command.downgrade(config, "base")
    assert _application_tables(db_engine) == set()

    command.upgrade(config, "head")
    assert _application_tables(db_engine) == EXPECTED_TABLES
    command.check(config)
