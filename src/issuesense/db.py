"""Database engine construction and safety checks."""

from __future__ import annotations

import re

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url

from issuesense.errors import ConfigurationError

# Each worktree uses its own test database, because the tests empty it.
_TEST_DATABASE_NAME = re.compile(r"issuesense(?:_[a-z0-9]+)?_test")


def make_engine(database_url: str) -> Engine:
    # Without hide_parameters an unexpected error would print issue texts.
    return create_engine(database_url, pool_pre_ping=True, hide_parameters=True)


def require_test_database(database_url: str) -> None:
    database = make_url(database_url).database
    if database is None or not _TEST_DATABASE_NAME.fullmatch(database):
        raise ConfigurationError(
            "Refusing to run tests: the target database must be issuesense_test "
            "or issuesense_<worktree>_test"
        )
