from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_db  # type: ignore[import-not-found]  # noqa: E402
from r6_guard import FINAL_REPOSITORIES  # type: ignore[import-not-found]  # noqa: E402


def _settings(
    name: str | None, allowed: tuple[str, ...], evaluation: str | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        database_url=f"postgresql+pg8000://u:p@h:1/{name}",
        evaluation_database_url=f"postgresql+pg8000://u:p@h:1/{evaluation or name}",
        allowed_repositories=allowed,
    )


def test_final_run_requires_the_dedicated_issuesense_r6_database() -> None:
    assert (
        r6_db.require_r6_database(
            tuple(FINAL_REPOSITORIES),
            settings=_settings("issuesense_r6", tuple(FINAL_REPOSITORIES)),
        )
        == "issuesense_r6"
    )
    with pytest.raises(r6_db.R6DatabaseError):
        r6_db.require_r6_database(
            tuple(FINAL_REPOSITORIES),
            settings=_settings("issuesense_eval", tuple(FINAL_REPOSITORIES)),
        )
    with pytest.raises(r6_db.R6DatabaseError):
        r6_db.require_r6_database(
            tuple(FINAL_REPOSITORIES), settings=_settings("issuesense_r6", ("astral-sh/ruff",))
        )


def test_database_and_evaluation_names_must_agree() -> None:
    with pytest.raises(r6_db.R6DatabaseError):
        r6_db.require_r6_database(
            tuple(FINAL_REPOSITORIES),
            settings=_settings("issuesense_r6", tuple(FINAL_REPOSITORIES), "issuesense_eval"),
        )


def test_rehearsal_database_is_limited_to_its_accepted_names() -> None:
    assert (
        r6_db.require_r6_database(
            settings=_settings("issuesense_r6_rehearsal", ("astral-sh/ruff",))
        )
        == "issuesense_r6_rehearsal"
    )
    assert (
        r6_db.require_r6_database(
            settings=_settings("issuesense_eval", ("astral-sh/uv", "astral-sh/ruff"))
        )
        == "issuesense_eval"
    )
    with pytest.raises(r6_db.R6DatabaseError):
        r6_db.require_r6_database(settings=_settings("some_other_database", ("astral-sh/ruff",)))


def test_drop_never_drops_the_final_issuesense_r6_database(monkeypatch: pytest.MonkeyPatch) -> None:
    import issuesense.config

    monkeypatch.setattr(
        issuesense.config,
        "load_settings",
        lambda: _settings("issuesense_r6", tuple(FINAL_REPOSITORIES)),
    )
    with pytest.raises(r6_db.R6DatabaseError, match="must never be dropped"):
        r6_db._command(["drop", "--yes"])


def test_the_import_rehearsal_has_its_own_database() -> None:
    name = "issuesense_r6_acquisition_rehearsal"
    assert r6_db.require_r6_database(settings=_settings(name, ("astral-sh/ruff",))) == name
    with pytest.raises(r6_db.R6DatabaseError):
        r6_db.require_r6_database(settings=_settings(name, tuple(FINAL_REPOSITORIES)))
