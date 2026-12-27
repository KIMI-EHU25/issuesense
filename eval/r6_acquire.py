"""The one guarded acquisition of R6: each repository is imported once, completely.

``start`` needs an empty database and no earlier record. ``resume`` continues
after a pause that the import itself has classified as a network pause
(``IngestPausedError``). It compares the protocol freeze, the database and the
stored position of every repository with the record of that pause, and refuses
at the first difference. No import ever begins again at its first issue.

Exit codes: 0 complete; 75 network pause, ``resume`` is permitted; every other
code is final. The record holds times, run numbers, counts and hashes only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from r6_db import require_r6_database
from r6_freeze import validate_protocol_freeze
from r6_guard import FINAL_REPOSITORIES
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.errors import IngestPausedError, IssueSenseError
from issuesense.models import Issue, Repository, SyncRun
from issuesense.safe_output import describe_failure, run_safely

SCHEMA = "issuesense-r6-acquisition-v1"
NETWORK_PAUSE = 75
NOT_STARTED: dict[str, object] = {"state": "not_started"}


class AcquisitionError(IssueSenseError):
    """The acquisition must not go on; the Manager and the Advisor decide."""


def database_identity(engine: Engine) -> dict[str, object]:
    with engine.connect() as connection:
        name, oid, system = connection.execute(
            text(
                "SELECT current_database(), (SELECT oid::bigint FROM pg_database "
                "WHERE datname = current_database()), "
                "(SELECT system_identifier::text FROM pg_control_system())"
            )
        ).one()
    return {"name": str(name), "oid": int(oid), "system_identifier": str(system)}


def position(engine: Engine, repository: str) -> dict[str, object]:
    """What is stored of one repository. Everything unclear is an error."""

    owner, _, name = repository.partition("/")
    with Session(engine) as session:
        repository_id = session.scalar(
            select(Repository.id).where(Repository.owner == owner, Repository.name == name)
        )
        if repository_id is None:
            return dict(NOT_STARTED)
        runs = session.scalars(select(SyncRun).where(SyncRun.repository_id == repository_id)).all()
        issues = session.scalar(
            select(func.count(Issue.id)).where(Issue.repository_id == repository_id)
        )
        if len(runs) != 1:
            raise AcquisitionError(f"{repository} has {len(runs)} import runs instead of one")
        run = runs[0]
        if run.mode != "full" or run.status not in ("running", "completed"):
            raise AcquisitionError(f"the import of {repository} is {run.mode}/{run.status}")
        if run.error_list or run.inserted_count != issues:
            raise AcquisitionError(f"the import of {repository} is not consistent")
        return {
            "state": run.status,
            "run_id": run.id,
            "started_at": run.started_at.astimezone(UTC).isoformat(),
            "checkpoint_sha256": hashlib.sha256((run.cursor or "").encode()).hexdigest(),
            "paging_complete": run.paging_complete,
            "issues": issues,
        }


def positions(engine: Engine, repositories: Sequence[str]) -> dict[str, dict[str, object]]:
    return {repository: position(engine, repository) for repository in repositories}


class Record:
    """The acquisition record: an identity and a list of events."""

    def __init__(self, path: Path, identity: dict[str, object], events: list[Any]) -> None:
        self.path, self.identity, self.events = path, identity, events

    @classmethod
    def load(cls, path: Path) -> Record:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            identity, events = payload["identity"], payload["events"]
            if payload["schema"] != SCHEMA or not events or not events[-1]["event"]:
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise AcquisitionError("the acquisition record is missing or unreadable") from exc
        return cls(path, identity, events)

    def add(self, event: str, **facts: object) -> None:
        self.events.append({"at": datetime.now(UTC).isoformat(), "event": event, **facts})
        payload = {"schema": SCHEMA, "identity": self.identity, "events": self.events}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, self.path)


def _open_record(
    mode: str, path: Path, engine: Engine, repositories: list[str], freeze: Path | None
) -> Record:
    identity: dict[str, object] = {
        "protocol_freeze_sha256": hashlib.sha256(freeze.read_bytes()).hexdigest()
        if freeze is not None
        else None,
        "database": database_identity(engine),
        "repositories": repositories,
    }
    if mode == "start":
        if path.exists():
            raise AcquisitionError("an acquisition record exists; a second start is not allowed")
        with Session(engine) as session:
            rows = [
                session.scalar(select(func.count()).select_from(table))
                for table in (Repository, SyncRun, Issue)
            ]
        if any(rows):
            raise AcquisitionError("the database is not empty; an acquisition starts only once")
        record = Record(path, identity, [])
        record.add("start")
        return record
    record = Record.load(path)
    last = record.events[-1]
    if last["event"] not in ("network_pause", "finished"):
        raise AcquisitionError(
            f"the last event is '{last['event']}', not a network pause; nothing is continued"
        )
    if record.identity != identity:
        raise AcquisitionError("freeze, database or repositories differ from the record")
    if last["positions"] != positions(engine, repositories):
        raise AcquisitionError("the stored position differs from the record of the pause")
    if last["event"] == "network_pause":
        record.add("resume", positions=last["positions"])
    return record


def _check_pause(
    repository: str, before: dict[str, object], stored: dict[str, object], run_id: int | None
) -> None:
    """A pause counts only if the paused run is stored and can be named."""

    if run_id is None:  # GitHub did not answer the first question: nothing may be different
        clear = stored == before
    else:
        clear = (stored["state"], stored.get("run_id")) == ("running", run_id) and before.get(
            "run_id", run_id
        ) == run_id
    if not clear:
        raise AcquisitionError(f"{repository}: the paused import run is not stored as recorded")


def acquire(
    engine: Engine, service: Any, record: Record, repositories: Sequence[str]
) -> dict[str, dict[str, object]]:
    for repository in repositories:
        before = position(engine, repository)
        if before["state"] == "completed":
            print(f"{repository}: complete, run={before['run_id']}; not fetched again", flush=True)
            continue
        print(f"{repository}: {before['state']}, from issue {before.get('issues', 0)}", flush=True)
        try:
            result = service.ingest(repository, full=True)
        except IngestPausedError as exc:
            _check_pause(repository, before, position(engine, repository), exc.run_id)
            raise
        if result.status != "completed":
            kinds = sorted({kind for _number, kind in result.errors})
            raise AcquisitionError(
                f"the import of {repository} ended as {result.status}: "
                f"{result.error_count} issues, {', '.join(kinds)}"
            )
        after = position(engine, repository)
        expected = before.get("run_id", result.run_id)
        if after["state"] != "completed" or not after["run_id"] == result.run_id == expected:
            raise AcquisitionError(f"the import of {repository} is not the recorded run")
        with Session(engine) as session:
            run = session.get_one(SyncRun, result.run_id)
            facts = {
                "run_id": run.id,
                "started_at": run.started_at.astimezone(UTC).isoformat(),
                "finished_at": run.finished_at.astimezone(UTC).isoformat()
                if run.finished_at
                else None,
                "issues": after["issues"],
                "upstream": result.upstream_total_end,
                "retries": result.retry_count,
                "api_points": result.api_points_used,
            }
        record.add("repository_complete", repository=repository, **facts)
        print(f"{repository}: " + " ".join(f"{k}={v}" for k, v in facts.items()), flush=True)
    return positions(engine, repositories)


def run(engine: Engine, service: Any, record: Record, repositories: Sequence[str]) -> int:
    """Acquire and record how it ended. Whatever is not a clear pause is final."""

    try:
        try:
            stored = acquire(engine, service, record, repositories)
        except IngestPausedError:
            record.add("network_pause", positions=positions(engine, repositories))
            print("network pause: the position is recorded, resume is permitted", flush=True)
            return NETWORK_PAUSE
        record.add("finished", positions=stored)
        return 0
    except BaseException as exc:
        reason = describe_failure(exc)
        record.add("stopped", reason=reason)
        if not isinstance(exc, Exception):
            raise
    print(f"STOPPED: {reason}", file=sys.stderr, flush=True)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    from issuesense.config import load_settings
    from issuesense.db import make_engine
    from issuesense.github.client import GraphQLClient, resolve_github_token
    from issuesense.github.source import GitHubSource
    from issuesense.ingest import IngestService

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("start", "resume"))
    parser.add_argument("--repositories", nargs="+", required=True)
    parser.add_argument("--protocol-freeze", type=Path)
    parser.add_argument("--record", type=Path, default=Path("runs/r6/acquisition.json"))
    parser.add_argument("--dataset", type=Path, default=Path("runs/r6/dataset.json"))
    parser.add_argument("--dataset-freeze", type=Path, default=Path("eval/r6-dataset-freeze.json"))
    args = parser.parse_args(argv)
    for stopped in (args.dataset, args.dataset_freeze):
        if stopped.exists():
            raise SystemExit(
                f"refusing acquisition: a frozen dataset artifact exists ({stopped}); "
                "no second acquisition is allowed"
            )
    repositories = list(args.repositories)
    if args.protocol_freeze is not None or set(repositories) & FINAL_REPOSITORIES:
        validate_protocol_freeze(args.protocol_freeze)
    settings = load_settings()
    require_r6_database(repositories, settings=settings)
    for repository in repositories:
        if not settings.repository_is_allowed(repository):
            raise SystemExit(f"repository is not allow-listed for this R6 run: {repository}")
    engine = make_engine(settings.database_url)
    try:
        record = _open_record(args.mode, args.record, engine, repositories, args.protocol_freeze)
        if record.events[-1]["event"] == "finished":
            print("the acquisition is complete; nothing fetched")
            return 0
        client = GraphQLClient(resolve_github_token())
        service = IngestService(
            engine,
            GitHubSource(client),
            settings,
            usage=client,
            restart_on_invalid_cursor=False,
        )
        return run(engine, service, record, repositories)
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(run_safely(main))
