from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_acquire  # type: ignore[import-not-found]  # noqa: E402


class _Completed:
    id = 77


class _FakeSession:
    def __init__(self, completed: object | None) -> None:
        self.completed = completed
        self.scalar_calls = 0

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def scalar(self, statement: object) -> object:
        self.scalar_calls += 1
        return SimpleNamespace(id=1)

    def scalars(self, statement: object) -> SimpleNamespace:
        return SimpleNamespace(first=lambda: self.completed)


def test_complete_full_import_is_skipped_without_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sqlalchemy.orm

    import issuesense.config
    import issuesense.db

    session = _FakeSession(_Completed())
    monkeypatch.setattr(sqlalchemy.orm, "Session", lambda engine: session)
    monkeypatch.setattr(
        issuesense.config,
        "load_settings",
        lambda: SimpleNamespace(
            database_url="postgresql+pg8000://u:p@h:1/issuesense_r6_rehearsal",
            evaluation_database_url="postgresql+pg8000://u:p@h:1/issuesense_r6_rehearsal",
            allowed_repositories=("astral-sh/ruff",),
            repository_is_allowed=lambda slug: slug == "astral-sh/ruff",
        ),
    )
    monkeypatch.setattr(
        issuesense.db, "make_engine", lambda url: SimpleNamespace(dispose=lambda: None)
    )
    before = session.scalar_calls
    assert (
        r6_acquire.main(
            [
                "--repositories",
                "astral-sh/ruff",
                "--dataset",
                str(tmp_path / "none.json"),
                "--dataset-freeze",
                str(tmp_path / "none-freeze.json"),
            ]
        )
        == 0
    )
    assert session.scalar_calls == before + 1
    text = capsys.readouterr().out
    assert "skip astral-sh/ruff" in text
    assert "nothing fetched" in text


def test_existing_dataset_or_freeze_refuses_step_one_before_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset.json"
    dataset.write_text("{}")
    called: list[object] = []

    def record_call(*args: object, **kwargs: object) -> str:
        called.append(args)
        return "x"

    monkeypatch.setattr(r6_acquire, "require_r6_database", record_call)
    with pytest.raises(SystemExit, match="refusing acquisition"):
        r6_acquire.main(
            [
                "--repositories",
                "astral-sh/ruff",
                "--dataset",
                str(dataset),
                "--dataset-freeze",
                str(tmp_path / "none.json"),
            ]
        )
    assert called == []
