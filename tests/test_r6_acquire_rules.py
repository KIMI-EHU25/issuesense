from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.models import Repository, SyncRun

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_acquire  # type: ignore[import-not-found]  # noqa: E402
from r6_guard import FINAL_REPOSITORIES, R6FreezeError  # type: ignore[import-not-found]  # noqa: E402

RUFF = "astral-sh/ruff"
T0 = datetime(2026, 12, 25, 12, tzinfo=UTC)


def _run(repository: str, tmp_path: Path, *more: str) -> int:
    return int(
        r6_acquire.main(
            [
                "--repositories",
                repository,
                "--dataset",
                str(tmp_path / "none.json"),
                "--dataset-freeze",
                str(tmp_path / "none-freeze.json"),
                *more,
            ]
        )
    )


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
        _run(repository, tmp_path, "--protocol-freeze", str(tmp_path / "missing.json"))


@pytest.mark.parametrize(
    ("mode", "status", "fetched"),
    [
        ("full", "completed", False),
        ("full", "failed", True),
        ("full", "running", True),
        ("full", "completed_with_errors", True),
        ("incremental", "completed", True),
    ],
)
def test_only_a_completed_full_import_counts_as_complete(
    clean_db: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    status: str,
    fetched: bool,
) -> None:
    with Session(clean_db) as session:
        repository = Repository(node_id="R_1", owner="astral-sh", name="ruff")
        session.add(repository)
        session.flush()
        session.add(
            SyncRun(
                repository_id=repository.id,
                mode=mode,
                status=status,
                started_at=T0,
                finished_at=None if status == "running" else T0,
            )
        )
        session.commit()
    calls: list[tuple[str, bool]] = []

    def ingest(self: object, slug: str, *, full: bool = False) -> SimpleNamespace:
        calls.append((slug, full))
        return SimpleNamespace(run_id=-1, status="completed")

    monkeypatch.setattr("issuesense.ingest.IngestService.ingest", ingest)
    monkeypatch.setattr("issuesense.github.client.resolve_github_token", lambda: "invented")
    monkeypatch.setattr("issuesense.db.make_engine", lambda url: clean_db)
    monkeypatch.setattr(
        "issuesense.config.load_settings",
        lambda: SimpleNamespace(
            database_url="unused",
            allowed_repositories=(RUFF,),
            incremental_overlap_seconds=300,
            repository_is_allowed=lambda slug: slug == RUFF,
        ),
    )
    monkeypatch.setattr(r6_acquire, "require_r6_database", lambda *args, **kwargs: "test")
    assert _run(RUFF, tmp_path) == 0
    assert calls == ([(RUFF, True)] if fetched else [])
