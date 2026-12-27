"""The dedicated R6 databases and their guard.

Real run: ``issuesense_r6`` in both ISSUESENSE_DB_NAME and
ISSUESENSE_EVAL_DB_NAME, with the three final repositories allow-listed.
Rehearsal: ``issuesense_r6_rehearsal`` with the stored development data,
``issuesense_r6_acquisition_rehearsal`` for an import from nothing, or the
development database ``issuesense_eval``.  A step refuses any other database.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from urllib.parse import unquote, urlsplit

from r6_guard import FINAL_REPOSITORIES

from issuesense.config import Settings, load_settings

R6_DATABASE = "issuesense_r6"
R6_REHEARSAL_DATABASE = "issuesense_r6_rehearsal"
R6_ACQUISITION_REHEARSAL_DATABASE = "issuesense_r6_acquisition_rehearsal"
REHEARSAL_DATABASES = (R6_REHEARSAL_DATABASE, R6_ACQUISITION_REHEARSAL_DATABASE)
DEV_DATABASE = "issuesense_eval"


class R6DatabaseError(RuntimeError):
    pass


def database_name(url: str) -> str:
    return unquote(urlsplit(url).path.lstrip("/"))


def require_r6_database(
    repositories: Sequence[str] | None = None, *, settings: Settings | None = None
) -> str:
    configured = settings if settings is not None else load_settings()
    name = database_name(configured.database_url)
    evaluation = database_name(configured.evaluation_database_url)
    if name != evaluation:
        raise R6DatabaseError(
            f"R6 requires one database for all steps; database={name}, evaluation={evaluation}"
        )
    if set(repositories or configured.allowed_repositories) & FINAL_REPOSITORIES:
        if name != R6_DATABASE:
            raise R6DatabaseError("R6 final run requires the dedicated issuesense_r6 database")
        if set(configured.allowed_repositories) != FINAL_REPOSITORIES:
            raise R6DatabaseError("R6 final run requires exactly the three final repositories")
    elif name not in {*REHEARSAL_DATABASES, DEV_DATABASE, R6_DATABASE}:
        raise R6DatabaseError(
            "R6 steps refuse a database other than issuesense_r6, a rehearsal database "
            "or the accepted development database issuesense_eval"
        )
    return name


def _command(argv: Sequence[str] | None = None) -> int:
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    from issuesense.config import load_settings as settings_loader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "drop"))
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)
    settings = settings_loader()
    name = require_r6_database(settings=settings)
    if name not in {R6_DATABASE, *REHEARSAL_DATABASES}:
        raise R6DatabaseError("init/drop is only for the dedicated R6 databases, not dev")
    if args.action == "drop" and name == R6_DATABASE:
        raise R6DatabaseError("issuesense_r6 is the final database and must never be dropped")
    admin = make_url(settings.database_url).set(database="postgres")
    engine = create_engine(admin, isolation_level="AUTOCOMMIT")
    try:
        if args.action == "init":
            with engine.connect() as connection:
                exists = connection.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
                ).first()
                if exists is None:
                    connection.execute(text(f'CREATE DATABASE "{name}"'))
            config = Config("alembic.ini")
            config.attributes["database_url"] = settings.database_url
            command.upgrade(config, "head")
            print(f"database {name} exists and is at head")
            return 0
        if not args.yes:
            raise SystemExit("drop requires --yes")
        with engine.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        print(f"dropped database {name}")
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    from issuesense.safe_output import run_safely

    raise SystemExit(run_safely(_command))
