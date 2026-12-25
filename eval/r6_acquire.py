"""Guarded full acquisition for R6 using the existing import; resumable."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from r6_db import require_r6_database
from r6_freeze import validate_protocol_freeze
from r6_guard import FINAL_REPOSITORIES


def main(argv: Sequence[str] | None = None) -> int:
    from sqlalchemy.orm import Session

    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.github.client import GraphQLClient, resolve_github_token
    from issuesense.github.source import GitHubSource
    from issuesense.ingest import IngestService
    from issuesense.models import SyncRun

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", nargs="+", required=True)
    parser.add_argument("--protocol-freeze", type=Path)
    args = parser.parse_args(argv)
    repositories = list(args.repositories)
    if args.protocol_freeze is not None or set(repositories) & FINAL_REPOSITORIES:
        validate_protocol_freeze(args.protocol_freeze)
    settings = load_settings()
    require_r6_database(repositories, settings=settings)
    for repository in repositories:
        if not settings.repository_is_allowed(repository):
            raise SystemExit(f"repository is not allow-listed for this R6 run: {repository}")
    client = GraphQLClient(resolve_github_token())
    source = GitHubSource(client)
    engine = make_engine(settings.database_url)
    try:
        service = IngestService(engine, source, settings, usage=client)
        for repository in repositories:
            print(
                f"acquire {repository}: started {datetime.now(UTC).isoformat()}",
                flush=True,
            )
            result = service.ingest(repository, full=True)
            with Session(engine) as session:
                run = session.get(SyncRun, result.run_id)
            if run is not None and run.finished_at is not None:
                print(
                    f"acquire {repository}: start_utc={run.started_at.astimezone(UTC).isoformat()} "
                    f"end_utc={run.finished_at.astimezone(UTC).isoformat()} "
                    f"mode={result.mode} status={result.status} inserted={result.inserted} "
                    f"updated={result.updated} unchanged={result.unchanged} "
                    f"upstream={result.upstream_total_end} retries={result.retry_count} "
                    f"api_points={result.api_points_used} errors={result.error_count}",
                    flush=True,
                )
            else:
                print(
                    f"acquire {repository}: no finished time (status={result.status}); "
                    "rerun this same command to resume",
                    flush=True,
                )
            if result.status != "completed":
                return 1
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
