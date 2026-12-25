"""Command-line entry points for IssueSense."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from issuesense import __version__
from issuesense.errors import IssueSenseError

if TYPE_CHECKING:
    from issuesense.ingest import IngestResult


def _search_limit(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("limit must be an integer from 1 to 100") from exc
    if not 1 <= value <= 100:
        raise argparse.ArgumentTypeError("limit must be an integer from 1 to 100")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="issuesense",
        description="Local historical issue ingestion and verification.",
    )
    parser.add_argument("--version", action="version", version=f"IssueSense {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    ingest = subparsers.add_parser("ingest", help="ingest or resume one repository")
    ingest.add_argument("repository", help="allow-listed GitHub owner/name")
    ingest.add_argument(
        "--full",
        action="store_true",
        help="start a full scan (or resume an unfinished run first)",
    )

    verify = subparsers.add_parser("verify", help="re-fetch and compare sampled issues")
    verify.add_argument("repository", help="ingested GitHub owner/name")

    evaluate = subparsers.add_parser(
        "evaluate", help="run the frozen corrected BM25 evaluation with tokenizer B2"
    )
    evaluate.add_argument(
        "--dataset",
        default="eval/datasets/dev-v1.json",
        help="frozen numbers-only development dataset",
    )
    evaluate.add_argument(
        "--output-dir",
        default="runs/r2a1",
        help="ignored directory for deterministic evaluation artifacts",
    )

    index_command = subparsers.add_parser("index", help="build the local bm25s index")
    index_command.add_argument("repository", help="stored GitHub owner/name")

    search_command = subparsers.add_parser("search", help="search the local bm25s index")
    search_command.add_argument("repository", help="stored GitHub owner/name")
    search_command.add_argument(
        "query",
        nargs="?",
        help="query text; omit it and pipe the query on standard input for private text",
    )
    search_command.add_argument("--limit", type=_search_limit, default=10)

    subparsers.add_parser("status", help="show local ingestion status")

    update = subparsers.add_parser(
        "update",
        help="refresh issues, evidence and both search indexes in one command",
    )
    update.add_argument("repository", help="allow-listed stored GitHub owner/name")
    update.add_argument("--keyword-index-root", type=Path, default=None)
    update.add_argument("--vector-index-root", type=Path, default=None)
    update.add_argument("--models-dir", type=Path, default=None)
    update.add_argument("--device", choices=("auto", "cpu", "mps"), default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    from sqlalchemy.exc import SQLAlchemyError

    try:
        if args.command == "ingest":
            return _run_ingest(args.repository, full=args.full)
        if args.command == "verify":
            return _run_verify(args.repository)
        if args.command == "evaluate":
            return _run_evaluate(args.dataset, args.output_dir)
        if args.command == "index":
            return _run_index(args.repository)
        if args.command == "search":
            query = args.query if args.query is not None else sys.stdin.read()
            return _run_search(args.repository, query, limit=args.limit)
        if args.command == "status":
            return _run_status()
        if args.command == "update":
            return _run_update(
                args.repository,
                keyword_index_root=args.keyword_index_root,
                vector_index_root=args.vector_index_root,
                models_dir=args.models_dir,
                device=args.device,
            )
    except KeyboardInterrupt:
        print(
            "Interrupted. A running ingestion can be resumed by rerunning ingest.",
            file=sys.stderr,
        )
        return 130
    except IssueSenseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"error: database operation failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - last-resort safe failure message
        print(f"error: unexpected failure ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 2


def _run_ingest(repository: str, *, full: bool) -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.github.client import GraphQLClient, resolve_github_token
    from issuesense.github.source import GitHubSource
    from issuesense.ingest import IngestService

    settings = load_settings()
    client = GraphQLClient(resolve_github_token())
    source = GitHubSource(client)
    engine = make_engine(settings.database_url)
    try:
        service = IngestService(engine, source, settings, usage=client)
        result = service.ingest(repository, full=full)
    finally:
        engine.dispose()
    print(format_ingest_result(result))
    return 0 if result.status == "completed" else 1


def format_ingest_result(result: IngestResult) -> str:
    from issuesense.status import format_failure_list

    summary = (
        f"run={result.run_id} mode={result.mode} status={result.status} "
        f"resumed={str(result.resumed).lower()} inserted={result.inserted} "
        f"updated={result.updated} unchanged={result.unchanged} "
        f"upstream_start={result.upstream_total_start} "
        f"upstream_end={result.upstream_total_end} retries={result.retry_count} "
        f"api_points={result.api_points_used} errors={result.error_count} "
        f"watermark={_format_time(result.watermark)}"
    )
    return f"{summary}\nfailed_issues={format_failure_list(result.errors)}"


def _run_verify(repository: str) -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.github.client import GraphQLClient, resolve_github_token
    from issuesense.github.source import GitHubSource
    from issuesense.verify import TARGETED_CATEGORIES, verify_repository

    settings = load_settings()
    if not settings.repository_is_allowed(repository):
        raise IssueSenseError("Repository is not in the configured allow-list")
    client = GraphQLClient(resolve_github_token())
    source = GitHubSource(client)
    engine = make_engine(settings.database_url)
    try:
        result = verify_repository(engine, source, repository)
    finally:
        engine.dispose()
    targeted_unique = len({number for numbers in result.targeted.values() for number in numbers})
    print(
        f"verify {result.repository_slug}: random={len(result.random_numbers)} "
        f"targeted_unique={targeted_unique} unique={result.checked} "
        f"mismatches={len(result.mismatches)}"
    )
    for category in TARGETED_CATEGORIES:
        numbers = result.targeted.get(category, ())
        if numbers:
            print(f"category {category}: " + ",".join(str(number) for number in numbers))
        else:
            print(f"category {category}: no real example")
    for mismatch in result.mismatches:
        print(f"mismatch issue={mismatch.issue_number} area={mismatch.area}")
    return 1 if result.mismatches else 0


def _run_evaluate(dataset_path: str, output_dir: str) -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.evaluation.bm25 import all_settings
    from issuesense.evaluation.dataset import load_dataset
    from issuesense.evaluation.runner import run_evaluation

    settings = load_settings()
    dataset = load_dataset(Path(dataset_path))
    engine = make_engine(settings.evaluation_database_url)
    try:
        result = run_evaluation(
            engine,
            dataset,
            Path(output_dir),
            settings=all_settings(("A", "B2")),
            workers=4,
            protocol_path=Path("eval/protocol-r2a1.md"),
        )
    finally:
        engine.dispose()
    selection = result["selection"]
    chosen = ",".join(
        f"{repository}={selection['chosen_on'][repository]['setting_index']}"
        for repository in sorted(selection["chosen_on"])
    )
    print(
        f"evaluate dataset={dataset.name} queries={len(dataset.queries)} "
        f"settings={len(result['settings'])} chosen_on={chosen} "
        f"final_setting={selection['final_setting_index']} output={output_dir}"
    )
    return 0


def _run_index(repository: str) -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.evaluation.final_setting import load_final_setting
    from issuesense.evaluation.search import build_search_index, index_directory

    settings = load_settings()
    if not settings.repository_is_allowed(repository):
        raise IssueSenseError("Repository is not in the configured allow-list")
    setting_index, setting = load_final_setting()
    engine = make_engine(settings.database_url)
    try:
        manifest = build_search_index(engine, repository, setting)
    finally:
        engine.dispose()
    print(
        f"indexed {repository} issues={manifest['issue_count']} "
        f"setting={setting_index} config_hash={setting.config_hash} "
        f"directory={index_directory(repository)}"
    )
    return 0


def _run_search(repository: str, query: str, *, limit: int) -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.evaluation.final_setting import load_final_setting
    from issuesense.evaluation.search import format_search_hits, search_repository

    settings = load_settings()
    engine = make_engine(settings.database_url)
    try:
        _, setting = load_final_setting()
        hits = search_repository(engine, repository, query, setting, limit=limit)
    finally:
        engine.dispose()
    output = format_search_hits(hits)
    if output:
        print(output)
    return 0


def _run_status() -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.status import collect_status, format_status

    settings = load_settings()
    engine = make_engine(settings.database_url)
    try:
        print(format_status(collect_status(engine)))
    finally:
        engine.dispose()
    return 0


def _run_update(
    repository: str,
    *,
    keyword_index_root: Path | None = None,
    vector_index_root: Path | None = None,
    models_dir: Path | None = None,
    device: str | None = None,
) -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.errors import ConfigurationError
    from issuesense.github.client import resolve_github_token
    from issuesense.update import update_repository

    settings = load_settings()
    if not settings.repository_is_allowed(repository):
        raise ConfigurationError("Repository is not in the configured allow-list")
    token = resolve_github_token()
    engine = make_engine(settings.database_url)
    try:
        update_repository(
            repository,
            settings=settings,
            engine=engine,
            token=token,
            keyword_index_root=keyword_index_root,
            vector_index_root=vector_index_root,
            models_dir=models_dir,
            device=device,
        )
    finally:
        engine.dispose()
    return 0


def _format_time(value: object) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else "none"


if __name__ == "__main__":
    raise SystemExit(main())
