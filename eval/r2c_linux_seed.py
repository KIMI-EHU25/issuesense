"""Seed the small invented example/widgets fixture for the R2c Linux gate."""

from __future__ import annotations

import json

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.models import Issue, Repository
from tests.contract_fakes import FIXTURE_REPOSITORY
from tests.test_api_support import seed_fixture_issues


def main() -> int:
    settings = load_settings()
    engine = make_engine(settings.database_url)
    with Session(engine) as session:
        repositories = session.scalar(select(func.count()).select_from(Repository))
    if repositories:
        raise SystemExit("the Linux gate database must be empty before seeding")
    seed_fixture_issues(engine)
    with Session(engine) as session:
        repository = session.scalar(select(Repository))
        issues = session.scalar(select(func.count()).select_from(Issue))
        assert repository is not None and issues is not None
        assert repository.owner + "/" + repository.name == FIXTURE_REPOSITORY
        print(
            json.dumps(
                {
                    "repository": FIXTURE_REPOSITORY,
                    "issues": int(issues),
                    "invented_fixture": True,
                },
                sort_keys=True,
            )
        )
    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
