"""Command line entry points: ``python -m issuesense.evidence fetch|show``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence

from sqlalchemy import select

from issuesense.config import load_settings, parse_repository_slug
from issuesense.db import make_engine
from issuesense.errors import ConfigurationError, IssueSenseError
from issuesense.evidence.fetch import EvidenceFetchService
from issuesense.evidence.provider import StoredEvidenceProvider
from issuesense.github.client import GraphQLClient, resolve_github_token
from issuesense.github.evidence_source import GraphQLEvidenceSource
from issuesense.models import Issue, Repository
from issuesense.safe_output import describe_failure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m issuesense.evidence",
        description="Fetch and show resolution evidence.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    fetch = subparsers.add_parser("fetch", help="fetch evidence for stored issues")
    fetch.add_argument("repository", help="stored GitHub owner/name")
    fetch.add_argument("--limit", type=int, default=None, help="limit this run's work list")
    fetch.add_argument("--batch-size", type=int, default=75)
    fetch.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="also retry issues whose last evidence fetch was incomplete",
    )
    fetch.add_argument(
        "--refresh",
        action="store_true",
        help="fetch every stored issue, including already complete rows",
    )
    fetch.add_argument(
        "--refresh-open-prs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "recheck up to 100 completed issues whose linked PR was last seen OPEN "
            "more than 24 hours ago"
        ),
    )
    show = subparsers.add_parser("show", help="show labels and source links for one issue")
    show.add_argument("repository", help="stored GitHub owner/name")
    show.add_argument("number", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        settings = load_settings()
        if args.command == "fetch":
            return _run_fetch(
                settings,
                args.repository,
                limit=args.limit,
                batch_size=args.batch_size,
                retry_incomplete=args.retry_incomplete,
                refresh=args.refresh,
                refresh_open_prs=args.refresh_open_prs,
            )
        return _run_show(settings, args.repository, args.number)
    except IssueSenseError as exc:
        print(f"error_type: {type(exc).__name__}", file=sys.stderr)
        if isinstance(exc, ConfigurationError):
            print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {describe_failure(exc)}", file=sys.stderr)
        return 1


def _run_fetch(
    settings: object,
    repository: str,
    *,
    limit: int | None,
    batch_size: int,
    retry_incomplete: bool,
    refresh: bool,
    refresh_open_prs: bool,
) -> int:
    from issuesense.config import Settings

    assert isinstance(settings, Settings)
    if not settings.repository_is_allowed(repository):
        raise ConfigurationError("Repository is not in the configured allow-list")
    engine = make_engine(settings.database_url)
    client = GraphQLClient(resolve_github_token())
    source = GraphQLEvidenceSource(client)
    service = EvidenceFetchService(
        engine,
        source,
        usage=client,
        batch_size=batch_size,
    )
    result = service.fetch(
        repository,
        limit=limit,
        retry_incomplete=retry_incomplete,
        refresh=refresh,
        refresh_open_prs=refresh_open_prs,
    )
    print(json.dumps(result.as_dict(), sort_keys=True))
    return 1 if result.interrupted else 0


def _run_show(settings: object, repository: str, number: int) -> int:
    from issuesense.config import Settings

    assert isinstance(settings, Settings)
    owner, name = parse_repository_slug(repository)
    engine = make_engine(settings.database_url)
    from sqlalchemy.orm import Session

    with Session(engine) as session:
        row = session.execute(
            select(Issue.id, Issue.node_id)
            .join(Repository, Repository.id == Issue.repository_id)
            .where(
                Repository.owner == owner,
                Repository.name == name,
                Issue.number == number,
            )
        ).one_or_none()
    if row is None:
        print("issue not found", file=sys.stderr)
        return 1
    evidence = StoredEvidenceProvider(engine).get_many([row[1]])[row[1]]
    print(f"issue: {repository}#{number}")
    print(f"availability: {evidence.availability.value}")
    print("labels: " + ", ".join(label.value for label in evidence.labels))
    print(f"items_total: {evidence.items_total}")
    print(f"truncated: {'true' if evidence.truncated else 'false'}")
    print(f"rules_version: {evidence.rules_version}")
    for item in evidence.items:
        if item.pull_request is not None:
            detail = (
                f"pull_request relation={item.pull_request.relation.value} "
                f"state={item.pull_request.state.value}"
            )
        elif item.comment is not None:
            detail = f"comment kind={item.comment.kind.value}"
        else:
            detail = "duplicate"
        print(f"- {detail} {item.source_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
