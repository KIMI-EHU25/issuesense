"""Database engine construction and safety checks."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url

from issuesense.errors import ConfigurationError

TEST_DATABASE_NAME = "issuesense_test"


def make_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True)


def require_test_database(database_url: str) -> None:
    database = make_url(database_url).database
    if database != TEST_DATABASE_NAME:
        raise ConfigurationError(
            "Refusing to run tests: the target database must be issuesense_test"
        )
