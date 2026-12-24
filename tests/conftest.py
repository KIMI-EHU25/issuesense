from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from issuesense.config import Settings, load_settings
from issuesense.db import make_engine, require_test_database

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALEMBIC_INI = PROJECT_ROOT / "alembic.ini"


def alembic_config(database_url: str) -> Config:
    config = Config(str(ALEMBIC_INI))
    config.attributes["database_url"] = database_url
    return config


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    settings = load_settings(PROJECT_ROOT / ".env")
    require_test_database(settings.test_database_url)
    return settings


@pytest.fixture(scope="session")
def db_engine(test_settings: Settings) -> Iterator[Engine]:
    database_url = test_settings.test_database_url
    require_test_database(database_url)
    engine = create_engine(database_url)
    with engine.begin() as connection:
        # The schema goes first: its tables use the extension's vector type.
        connection.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
        connection.execute(text("DROP EXTENSION IF EXISTS vector"))
        connection.execute(text("CREATE SCHEMA public"))
    engine.dispose()
    command.upgrade(alembic_config(database_url), "head")
    engine = make_engine(database_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def clean_db(db_engine: Engine) -> Iterator[Engine]:
    with db_engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE TABLE duplicate_link, issue_text_version, issue, "
                "sync_run, repository RESTART IDENTITY CASCADE"
            )
        )
    yield db_engine


@pytest.fixture
def session_factory(clean_db: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=clean_db, expire_on_commit=False)
