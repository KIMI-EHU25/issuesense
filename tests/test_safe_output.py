"""No program may show an input value when it fails."""

from __future__ import annotations

import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from issuesense import cli
from issuesense.config import Settings
from issuesense.errors import IngestFailedError, IssueSenseError
from issuesense.ingest import IngestService
from issuesense.safe_output import describe_failure, run_safely
from tests.factories import make_issue
from tests.stub_source import StubSource
from tests.test_ingest import _drop_failure_trigger, _install_failure_trigger, _latest_run

SENTINEL = "SENTINEL-issue-text-4711"


def _settings(engine: Engine) -> Settings:
    url = engine.url.render_as_string(hide_password=False)
    return Settings(
        database_url=url,
        test_database_url=url,
        allowed_repositories=("owner/repo",),
        incremental_overlap_seconds=300,
    )


def _source() -> StubSource:
    return StubSource(
        [
            make_issue(node_id=f"I_{n}", number=n, title=f"{SENTINEL} {n}", body=f"{SENTINEL} body")
            for n in (1, 2, 3)
        ]
    )


@pytest.fixture
def refusing_database(clean_db: Engine) -> Iterator[Engine]:
    """PostgreSQL quotes the title of issue 2 in its own error message."""

    _install_failure_trigger(
        clean_db,
        name="tests_quote_title",
        table="issue",
        body=(
            "IF NEW.number = 2 THEN RAISE EXCEPTION 'cannot store %', NEW.title "
            "USING DETAIL = NEW.body, ERRCODE = '22021'; END IF; RETURN NEW;"
        ),
    )
    yield clean_db
    _drop_failure_trigger(clean_db, "tests_quote_title", "issue")


def _raw_error(engine: Engine) -> SQLAlchemyError:
    with engine.connect() as connection, pytest.raises(SQLAlchemyError) as caught:
        connection.execute(text("SELECT CAST(:value AS integer)"), {"value": SENTINEL})
    return caught.value


def test_hidden_parameters_alone_do_not_hide_the_value(clean_db: Engine) -> None:
    error = _raw_error(clean_db)
    assert SENTINEL in str(error)  # the driver message itself quotes it
    name = type(error).__name__
    assert describe_failure(error) == f"database operation failed ({name}, SQLSTATE 22P02)"


def test_a_failed_import_command_names_issue_and_code_but_no_text(
    refusing_database: Engine,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("issuesense.config.load_settings", lambda: _settings(refusing_database))
    monkeypatch.setattr("issuesense.github.client.resolve_github_token", lambda: "invented-token")
    monkeypatch.setattr("issuesense.github.source.GitHubSource", lambda client: _source())
    assert cli.main(["ingest", "owner/repo", "--full"]) == 1
    captured = capfd.readouterr()
    shown = captured.out + captured.err + caplog.text
    assert SENTINEL not in shown and "invented-token" not in shown
    for fact in ("owner/repo", "at issue 2", "database_error_22021", "import run 1", "again"):
        assert fact in captured.err
    run = _latest_run(refusing_database)
    assert (run.status, run.error_list) == (
        "failed",
        [{"issue_number": 2, "error_type": "database_error_22021"}],
    )
    assert cli.main(["status"]) == 0
    assert SENTINEL not in "".join(capfd.readouterr())


def test_the_error_that_leaves_the_import_carries_no_raw_error(refusing_database: Engine) -> None:
    service = IngestService(refusing_database, _source(), _settings(refusing_database))
    with pytest.raises(IngestFailedError) as caught:
        service.ingest("owner/repo", full=True)
    error = caught.value
    assert error.__cause__ is None and error.__context__ is None
    assert SENTINEL not in "".join(traceback.format_exception(error))
    assert (error.run_id, error.issue_number) == (1, 2)


def test_an_error_in_the_text_history_belongs_to_the_right_issue(clean_db: Engine) -> None:
    _install_failure_trigger(
        clean_db,
        name="tests_refuse_version",
        table="issue_text_version",
        body=(
            f"IF NEW.text = '{SENTINEL} 2' THEN RAISE EXCEPTION '%', NEW.text; END IF; RETURN NEW;"
        ),
    )
    try:
        with pytest.raises(IngestFailedError) as caught:
            IngestService(clean_db, _source(), _settings(clean_db)).ingest("owner/repo", full=True)
    finally:
        _drop_failure_trigger(clean_db, "tests_refuse_version", "issue_text_version")
    assert caught.value.issue_number == 2


@pytest.mark.parametrize("where", ["_ensure_repository", "_start_or_resume_run", "_finalize_run"])
def test_errors_outside_the_page_are_described_too(
    clean_db: Engine, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    raw = _raw_error(clean_db)

    def fail(*args: object, **kwargs: object) -> None:
        raise raw

    service = IngestService(clean_db, _source(), _settings(clean_db))
    monkeypatch.setattr(service, where, fail)
    with pytest.raises(IngestFailedError, match="database_error_22P02") as caught:
        service.ingest("owner/repo", full=True)
    assert SENTINEL not in "".join(traceback.format_exception(caught.value))
    assert caught.value.issue_number is None


def test_run_safely_prints_names_only(clean_db: Engine, capfd: pytest.CaptureFixture[str]) -> None:
    def failing(error: BaseException) -> Callable[[], int]:
        def main() -> int:
            raise error

        return main

    raw = _raw_error(clean_db)
    chained = IssueSenseError("an expected failure")
    chained.__cause__ = raw
    cases: list[tuple[BaseException, int, str]] = [
        (raw, 1, "SQLSTATE 22P02"),
        (ValueError(SENTINEL), 1, "unexpected failure (ValueError at test_safe_output.py:"),
        (KeyError(SENTINEL), 1, "KeyError"),
        (chained, 1, "error: an expected failure"),
        (KeyboardInterrupt(SENTINEL), 130, "Interrupted."),
    ]
    for error, code, wanted in cases:
        assert run_safely(failing(error)) == code
        captured = capfd.readouterr()
        assert wanted in captured.err and captured.err.count("\n") == 1
        assert SENTINEL not in captured.out + captured.err
    assert run_safely(lambda: 0) == 0


def test_a_code_that_is_not_a_code_is_not_shown() -> None:
    from sqlalchemy.exc import ProgrammingError

    for code in (SENTINEL, 5, None):
        error = ProgrammingError("x", {}, Exception({"C": code, "M": SENTINEL}))
        assert describe_failure(error) == "database operation failed (ProgrammingError)"


@pytest.mark.parametrize("module", ["issuesense.evidence", "issuesense.embeddings"])
def test_other_commands_describe_a_database_error(
    clean_db: Engine,
    module: str,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import importlib

    raw = _raw_error(clean_db)

    def fail(*args: object, **kwargs: object) -> None:
        raise raw

    program = importlib.import_module(f"{module}.__main__")
    monkeypatch.setattr(program, "load_settings", fail)
    arguments = {
        "issuesense.evidence": ["show", "owner/repo", "1"],
        "issuesense.embeddings": ["status"],
    }
    assert program.main(arguments[module]) == 1
    captured = capfd.readouterr()
    assert "SQLSTATE 22P02" in captured.err
    assert SENTINEL not in captured.out + captured.err


@pytest.mark.parametrize(
    "tool",
    [
        "db",
        "acquire",
        "reference_check",
        "dataset",
        "build_vectors",
        "evaluate",
        "decide",
        "speed",
        "phase1",
    ],
)
def test_every_tool_of_the_final_evaluation_ends_without_a_traceback(
    tool: str, tmp_path: Path
) -> None:
    """A real process: the first own function fails with a value in its message."""

    root = Path(__file__).resolve().parents[1]
    code = (
        "import argparse, runpy, sys\n"
        f"sys.path.insert(0, {str(root / 'eval')!r}); sys.argv = ['tool']\n"
        "def fail(*a, **k): raise ValueError('" + SENTINEL + "')\n"
        "argparse.ArgumentParser.parse_args = fail\n"
        f"runpy.run_path({str(root / 'eval' / f'r6_{tool}.py')!r}, run_name='__main__')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path
    )
    assert done.returncode == 1
    assert "unexpected failure (ValueError" in done.stderr
    assert SENTINEL not in done.stdout + done.stderr and "Traceback" not in done.stderr
