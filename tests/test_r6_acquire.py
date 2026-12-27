"""The acquisition is started once, and only a proven network pause continues."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from issuesense.config import Settings
from issuesense.errors import RetryLimitError
from issuesense.github.models import FetchProblem, IssueData, IssuePage
from issuesense.ingest import IngestService
from issuesense.models import Issue, SyncRun
from tests.factories import T4, make_issue
from tests.stub_source import StubSource

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_acquire  # type: ignore[import-not-found]  # noqa: E402
from r6_guard import FINAL_REPOSITORIES, R6FreezeError  # type: ignore[import-not-found]  # noqa: E402

ONE, TWO = "owner/one", "owner/two"
SENTINEL = "SENTINEL-issue-text-4711"


def _issues(slug: str, count: int = 6) -> list[IssueData]:
    return [
        make_issue(
            node_id=f"I_{slug}_{number}",
            number=number,
            title=f"{SENTINEL} {number}",
            url=f"https://example.test/{slug}/issues/{number}",
        )
        for number in range(1, count + 1)
    ]


class Hub:
    """Two repositories behind one connection that a test can disturb."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.sources = {
            slug: StubSource(_issues(slug), repo_name=slug, repo_node_id=f"R_{slug}")
            for slug in (ONE, TWO)
        }
        self.pages: list[tuple[str, str | None]] = []
        self.disturb_at: tuple[str, str | None] | None = None
        self.disturbance: Any = None
        self.offline = False

    def _ask(self, owner: str, name: str) -> StubSource:
        if self.offline:
            raise RetryLimitError("GitHub request failed after network retries")
        return self.sources[f"{owner}/{name}"]

    def repository_overview(self, owner: str, name: str, **more: Any) -> Any:
        return self._ask(owner, name).repository_overview(owner, name, **more)

    def fetch_issue_page(self, owner: str, name: str, *, cursor: Any, **more: Any) -> IssuePage:
        if (f"{owner}/{name}", cursor) == self.disturb_at and self.disturbance is not None:
            self.disturbance()
        page = self._ask(owner, name).fetch_issue_page(owner, name, cursor=cursor, **more)
        self.pages.append((f"{owner}/{name}", cursor))
        return page

    def fetch_issue_identifiers(self, owner: str, name: str, **more: Any) -> Any:
        return self._ask(owner, name).fetch_issue_identifiers(owner, name, **more)

    def lookup_node(self, node_id: str) -> Any:
        raise AssertionError("no issue is missing in these tests")

    def go_offline(self) -> None:
        self.offline = True


def _service(engine: Engine, hub: Hub) -> IngestService:
    settings = Settings(
        database_url="postgresql+pg8000://unused:unused@127.0.0.1:1/unused",
        test_database_url="postgresql+pg8000://unused:unused@127.0.0.1:1/unused_test",
        allowed_repositories=(ONE, TWO),
        incremental_overlap_seconds=300,
    )
    return IngestService(
        engine, hub, settings, page_size=2, now=lambda: T4, restart_on_invalid_cursor=False
    )


def _go(
    engine: Engine, hub: Hub, path: Path, mode: str = "start", freeze: Path | None = None
) -> int:
    record = r6_acquire._open_record(mode, path, engine, [ONE, TWO], freeze)
    if record.events[-1]["event"] == "finished":
        return 0
    return int(r6_acquire.run(engine, _service(engine, hub), record, [ONE, TWO]))


def _events(path: Path) -> list[str]:
    return [event["event"] for event in json.loads(path.read_text())["events"]]


def _stored(engine: Engine) -> tuple[list[tuple[int, str, str, int]], int]:
    with Session(engine) as session:
        runs = session.scalars(select(SyncRun).order_by(SyncRun.id)).all()
        rows = [(run.id, run.status, run.cursor or "", run.inserted_count) for run in runs]
        return rows, session.scalar(select(func.count(Issue.id))) or 0


@pytest.fixture
def hub(clean_db: Engine) -> Hub:
    return Hub(clean_db)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "acquisition.json"


def test_a_complete_acquisition_reads_every_page_once(
    clean_db: Engine, hub: Hub, path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    assert _go(clean_db, hub, path) == 0
    assert _events(path) == ["start", "repository_complete", "repository_complete", "finished"]
    assert _stored(clean_db) == (
        [(1, "completed", "cursor:6", 6), (2, "completed", "cursor:6", 6)],
        12,
    )
    assert len(hub.pages) == len(set(hub.pages)) == 6
    assert _go(clean_db, hub, path, "resume") == 0
    assert len(hub.pages) == 6
    assert SENTINEL not in path.read_text() + "".join(capfd.readouterr())


@pytest.mark.parametrize("at", [(ONE, "cursor:2"), (TWO, "cursor:4"), (TWO, None)])
def test_a_network_pause_continues_the_same_run_at_its_checkpoint(
    clean_db: Engine, hub: Hub, path: Path, at: tuple[str, str | None]
) -> None:
    hub.disturb_at, hub.disturbance = at, hub.go_offline
    assert _go(clean_db, hub, path) == r6_acquire.NETWORK_PAUSE
    paused, _count = _stored(clean_db)
    assert paused[-1][1:3] == ("running", at[1] or "")
    assert _go(clean_db, hub, path, "resume") == r6_acquire.NETWORK_PAUSE  # still offline
    assert _stored(clean_db)[0] == paused

    hub.offline, hub.disturbance = False, None
    assert _go(clean_db, hub, path, "resume") == 0
    rows, issues = _stored(clean_db)
    assert [row[0] for row in rows] == [1, 2] and issues == 12
    assert all(row[1:] == ("completed", "cursor:6", 6) for row in rows)
    assert len(hub.pages) == len(set(hub.pages)) == 6
    assert _events(path).count("start") == 1
    assert _events(path).count("network_pause") == _events(path).count("resume") == 2


def test_a_pause_before_the_first_answer_has_stored_nothing_and_may_continue(
    clean_db: Engine, hub: Hub, path: Path
) -> None:
    hub.offline = True
    assert _go(clean_db, hub, path) == r6_acquire.NETWORK_PAUSE
    positions = json.loads(path.read_text())["events"][-1]["positions"]
    assert positions == {ONE: {"state": "not_started"}, TWO: {"state": "not_started"}}
    assert _stored(clean_db) == ([], 0)
    hub.offline = False
    assert _go(clean_db, hub, path, "resume") == 0


def _raise(error: BaseException) -> Any:
    def disturbance() -> None:
        raise error

    return disturbance


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(f"unexpected {SENTINEL}"),
        OperationalError("SELECT 1", {"title": SENTINEL}, Exception(f"connection lost {SENTINEL}")),
        KeyboardInterrupt(),
    ],
    ids=["python", "database-connection", "interrupted"],
)
def test_any_other_end_after_partial_progress_is_final(
    clean_db: Engine,
    hub: Hub,
    path: Path,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    error: BaseException,
) -> None:
    hub.disturb_at, hub.disturbance = (ONE, "cursor:4"), _raise(error)
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            _go(clean_db, hub, path)
    else:
        assert _go(clean_db, hub, path) == 1
    assert _events(path) == ["start", "stopped"]
    before = _stored(clean_db)
    assert before[1] == 4
    hub.disturbance = None
    pages = len(hub.pages)
    with pytest.raises(r6_acquire.AcquisitionError, match="not a network pause"):
        _go(clean_db, hub, path, "resume")
    with pytest.raises(r6_acquire.AcquisitionError, match="second start"):
        _go(clean_db, hub, path)
    assert (_stored(clean_db), len(hub.pages)) == (before, pages)
    output = "".join(capfd.readouterr()) + caplog.text + path.read_text()
    assert SENTINEL not in output


def test_a_rejected_page_position_does_not_begin_a_second_import(
    clean_db: Engine, hub: Hub, path: Path
) -> None:
    hub.sources[ONE].invalid_cursor_on_calls = {2}
    assert _go(clean_db, hub, path) == 1
    assert _events(path)[-1] == "stopped"
    assert len(_stored(clean_db)[0]) == 1


def test_an_import_with_a_failed_issue_is_not_a_complete_import(
    clean_db: Engine, hub: Hub, path: Path
) -> None:
    issues = hub.sources[ONE].issues
    issues[3] = make_issue(
        node_id="I_x", number=4, fetch_problems=(FetchProblem(4, "GRAPHQL_ERROR"),)
    )
    assert _go(clean_db, hub, path) == 1
    reason = json.loads(path.read_text())["events"][-1]["reason"]
    assert "completed_with_errors" in reason and "GRAPHQL_ERROR" in reason
    assert not [page for page in hub.pages if page[0] == TWO]


def test_a_pause_is_final_if_the_state_cannot_be_read(
    clean_db: Engine,
    hub: Hub,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    real = r6_acquire.position

    def unreadable_when_offline(engine: Engine, repository: str) -> Any:
        if hub.offline:
            raise OperationalError("SELECT", {}, Exception(SENTINEL))
        return real(engine, repository)

    monkeypatch.setattr(r6_acquire, "position", unreadable_when_offline)
    hub.disturb_at, hub.disturbance = (ONE, "cursor:2"), hub.go_offline
    assert _go(clean_db, hub, path) == 1
    assert _events(path)[-1] == "stopped"
    assert SENTINEL not in "".join(capfd.readouterr()) + path.read_text()


def test_a_pause_is_final_if_the_import_run_is_missing(
    clean_db: Engine, hub: Hub, path: Path
) -> None:
    def lose_the_run() -> None:
        with Session(clean_db) as session:
            session.execute(delete(SyncRun))
            session.commit()
        hub.go_offline()

    hub.disturb_at, hub.disturbance = (ONE, "cursor:2"), lose_the_run
    assert _go(clean_db, hub, path) == 1
    assert _events(path)[-1] == "stopped"


def test_a_pause_is_final_if_another_run_is_stored(clean_db: Engine, hub: Hub, path: Path) -> None:
    def exchange_the_run() -> None:
        with Session(clean_db) as session:
            run = session.scalars(select(SyncRun)).one()
            other = SyncRun(
                repository_id=run.repository_id,
                mode="full",
                started_at=run.started_at,
                cursor=run.cursor,
                inserted_count=run.inserted_count,
            )
            session.delete(run)
            session.flush()
            session.add(other)
            session.commit()
        hub.go_offline()

    hub.disturb_at, hub.disturbance = (ONE, "cursor:2"), exchange_the_run
    assert _go(clean_db, hub, path) == 1
    assert "not stored as recorded" in json.loads(path.read_text())["events"][-1]["reason"]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"status": "failed", "finished_at": T4}, "full/failed"),
        ({"status": "completed_with_errors", "finished_at": T4}, "full/completed_with_errors"),
        ({"mode": "incremental"}, "incremental/completed"),
        ({"inserted_count": 5}, "not consistent"),
        ({"error_list": [{"issue_number": 1, "error_type": "x"}]}, "not consistent"),
    ],
)
def test_a_position_that_is_not_clear_is_an_error(
    clean_db: Engine, hub: Hub, path: Path, values: dict[str, Any], message: str
) -> None:
    assert _go(clean_db, hub, path) == 0
    with Session(clean_db) as session:
        session.execute(update(SyncRun).where(SyncRun.id == 1).values(**values))
        session.commit()
    with pytest.raises(r6_acquire.AcquisitionError, match=message):
        r6_acquire.position(clean_db, ONE)
    assert r6_acquire.position(clean_db, TWO)["state"] == "completed"


def test_a_process_that_vanished_is_not_continued(clean_db: Engine, hub: Hub, path: Path) -> None:
    hub.disturb_at, hub.disturbance = (ONE, "cursor:2"), hub.go_offline
    assert _go(clean_db, hub, path) == r6_acquire.NETWORK_PAUSE
    payload = json.loads(path.read_text())
    payload["events"] = payload["events"][:1]  # killed before it could write how it ended
    path.write_text(json.dumps(payload))
    hub.offline = False
    with pytest.raises(r6_acquire.AcquisitionError, match="'start', not a network pause"):
        _go(clean_db, hub, path, "resume")


@pytest.mark.parametrize(
    "change", ["cursor", "issue", "second_run", "status", "database", "freeze"]
)
def test_resume_refuses_every_difference_and_leaves_the_record_alone(
    clean_db: Engine,
    hub: Hub,
    path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    freeze = tmp_path / "freeze.json"
    freeze.write_text("signed")
    hub.disturb_at, hub.disturbance = (ONE, "cursor:2"), hub.go_offline
    assert _go(clean_db, hub, path, freeze=freeze) == r6_acquire.NETWORK_PAUSE
    hub.offline = False
    with Session(clean_db) as session:
        if change == "cursor":
            session.execute(update(SyncRun).values(cursor="cursor:4"))
        elif change == "issue":
            session.execute(delete(Issue).where(Issue.number == 1))
        elif change == "status":
            session.execute(update(SyncRun).values(status="failed", finished_at=T4))
        elif change == "second_run":
            repository_id = session.scalars(select(SyncRun.repository_id)).one()
            session.add(SyncRun(repository_id=repository_id, mode="full", started_at=T4))
        session.commit()
    if change == "database":
        monkeypatch.setattr(r6_acquire, "database_identity", lambda engine: {"name": "other"})
    if change == "freeze":
        freeze.write_text("signed again")
    before, pages = path.read_text(), len(hub.pages)
    with pytest.raises(r6_acquire.AcquisitionError):
        _go(clean_db, hub, path, "resume", freeze)
    assert (path.read_text(), len(hub.pages)) == (before, pages)


def test_start_needs_an_empty_database_and_resume_needs_a_record(
    clean_db: Engine, hub: Hub, path: Path
) -> None:
    with pytest.raises(r6_acquire.AcquisitionError, match="missing or unreadable"):
        _go(clean_db, hub, path, "resume")
    assert _go(clean_db, hub, path) == 0
    path.unlink()
    with pytest.raises(r6_acquire.AcquisitionError, match="not empty"):
        _go(clean_db, hub, path)
    assert not path.exists()


def _main(repository: str, dataset: Path, *more: str) -> int:
    missing = str(dataset.parent / "no-freeze.json")
    names = ["start", "--repositories", repository, "--dataset", str(dataset)]
    return int(r6_acquire.main([*names, "--dataset-freeze", missing, *more]))


@pytest.mark.parametrize("repository", sorted(FINAL_REPOSITORIES))
def test_a_final_repository_is_not_fetched_without_a_signed_freeze(
    repository: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def not_allowed(*args: object, **kwargs: object) -> None:
        raise AssertionError("nothing may start without the protocol freeze")

    monkeypatch.setattr(r6_acquire, "require_r6_database", not_allowed)
    monkeypatch.setattr("issuesense.github.client.resolve_github_token", not_allowed)
    monkeypatch.setattr("issuesense.db.make_engine", not_allowed)
    with pytest.raises(R6FreezeError):
        _main(
            repository, tmp_path / "none.json", "--protocol-freeze", str(tmp_path / "missing.json")
        )


def test_an_existing_dataset_refuses_the_acquisition_before_the_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset.json"
    dataset.write_text("{}")
    called: list[object] = []
    monkeypatch.setattr(r6_acquire, "require_r6_database", lambda *a, **k: called.append(a))
    with pytest.raises(SystemExit, match="refusing acquisition"):
        _main("astral-sh/ruff", dataset)
    assert called == []


def test_main_connects_the_import_without_a_restart(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run(engine: Engine, service: Any, record: Any, repositories: list[str]) -> int:
        seen.update(restart=service._restart_on_invalid_cursor, repositories=repositories)
        return 75

    settings = SimpleNamespace(
        database_url="unused",
        repository_is_allowed=lambda slug: slug == ONE,
        incremental_overlap_seconds=300,
    )
    monkeypatch.setattr(r6_acquire, "run", run)
    monkeypatch.setattr(r6_acquire, "require_r6_database", lambda *a, **k: "test")
    monkeypatch.setattr("issuesense.github.client.resolve_github_token", lambda: "invented")
    monkeypatch.setattr("issuesense.db.make_engine", lambda url: clean_db)
    monkeypatch.setattr("issuesense.config.load_settings", lambda: settings)
    record = str(tmp_path / "record.json")
    assert _main(ONE, tmp_path / "none.json", "--record", record) == 75
    assert seen == {"restart": False, "repositories": [ONE]}
    with pytest.raises(SystemExit, match="not allow-listed"):
        _main(TWO, tmp_path / "none.json", "--record", record)
