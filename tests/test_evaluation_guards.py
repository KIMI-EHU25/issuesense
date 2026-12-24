"""Two guards that deliberate breaks showed to be missing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from issuesense import cli
from issuesense.errors import IssueSenseError
from issuesense.evaluation.bootstrap import interval


def test_interval_leaves_out_two_and_a_half_percent_on_each_side() -> None:
    # 0..1000 has 1001 values, so the 2.5% point is 25 and the 97.5% point is 975.
    assert interval([float(value) for value in range(1001)]) == (25.0, 975.0)


def test_evaluate_reads_the_evaluation_database_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened: list[str] = []
    monkeypatch.setenv("ISSUESENSE_DATABASE_URL", "postgresql+pg8000://u:p@127.0.0.1/product")
    monkeypatch.setenv(
        "ISSUESENSE_TEST_DATABASE_URL", "postgresql+pg8000://u:p@127.0.0.1/issuesense_test"
    )
    monkeypatch.setenv("ISSUESENSE_EVAL_DATABASE_URL", "postgresql+pg8000://u:p@127.0.0.1/frozen")

    def fake_engine(url: str) -> Any:
        opened.append(url)
        return SimpleNamespace(dispose=lambda: None)

    def stop(*_: object, **__: object) -> Any:
        raise IssueSenseError("stopped by the test")

    monkeypatch.setattr("issuesense.db.make_engine", fake_engine)
    monkeypatch.setattr("issuesense.evaluation.runner.run_evaluation", stop)
    assert cli.main(["evaluate", "--output-dir", str(tmp_path)]) == 1
    assert [url.rsplit("/", 1)[1] for url in opened] == ["frozen"]
