from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense import cli, update
from issuesense.config import Settings
from issuesense.errors import AuthenticationError, IssueSenseError
from issuesense.ingest import IngestService
from issuesense.models import Issue, IssueEvidenceState
from tests.factories import make_issue
from tests.stub_source import StubSource
from tests.test_evidence_fetch import FakeEvidenceSource, _raw_issue


def _ingest_ok() -> SimpleNamespace:
    return SimpleNamespace(
        inserted=1,
        updated=2,
        unchanged=3,
        error_count=0,
        retry_count=1,
        api_points_used=4,
        upstream_total_end=10,
        status="completed",
    )


def _evidence_ok() -> SimpleNamespace:
    return SimpleNamespace(
        selected=1,
        complete=1,
        incomplete=0,
        failed=0,
        retry_count=0,
        api_points_used=1,
        interrupted=False,
    )


class _IssueService:
    def __init__(self, calls: list[str], fail: bool) -> None:
        self.calls = calls
        self.fail = fail

    def __call__(self, *args: object, **kwargs: object) -> _IssueService:
        self.calls.append("issues")
        return self

    def ingest(self, repository: str) -> SimpleNamespace:
        if self.fail:
            raise IssueSenseError("issues failed")
        return _ingest_ok()


class _EvidenceService:
    def __init__(self, calls: list[str], fail: bool) -> None:
        self.calls = calls
        self.fail = fail

    def __call__(self, *args: object, **kwargs: object) -> _EvidenceService:
        return self

    def fetch(self, repository: str, *, retry_incomplete: bool = False) -> SimpleNamespace:
        assert retry_incomplete is True
        self.calls.append("evidence")
        if self.fail:
            raise IssueSenseError("evidence failed")
        return _evidence_ok()


def _step_stub(
    name: str,
    calls: list[str],
    fail: bool,
) -> Callable[..., update.StepReport]:
    def stub(
        engine: object,
        repository: str,
        index_root: object,
        *args: object,
        out: Callable[[str], None],
        clock: Callable[[], float],
        completed: list[str],
    ) -> update.StepReport:
        calls.append(name)
        if fail:
            raise IssueSenseError(f"{name} failed")
        report = update.StepReport(name, 0.0, (("issues", 1), ("changed", 1)))
        out(report.line())
        completed.append(name)
        return report

    return stub


def _settings_for_update() -> Settings:
    return Settings(
        database_url="postgresql+pg8000://unused:unused@127.0.0.1:1/unused",
        test_database_url="postgresql+pg8000://unused:unused@127.0.0.1:1/unused_test",
        allowed_repositories=("astral-sh/uv",),
        incremental_overlap_seconds=300,
    )


def _unused_engine() -> Engine:
    return cast(Engine, object())


def _patch_success(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    monkeypatch.setattr(update, "GraphQLClient", lambda token: object())
    monkeypatch.setattr(update, "IngestService", _IssueService(calls, False))
    monkeypatch.setattr(update, "EvidenceFetchService", _EvidenceService(calls, False))
    monkeypatch.setattr(update, "_keyword_step", _step_stub("keyword", calls, False))
    monkeypatch.setattr(update, "_vector_step", _step_stub("vectors", calls, False))


def test_update_normal_run_has_one_timed_numeric_line_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    lines: list[str] = []
    _patch_success(monkeypatch, calls)
    report = update.update_repository(
        "astral-sh/uv",
        settings=_settings_for_update(),
        engine=_unused_engine(),
        token="test-token",
        issue_source=object(),
        evidence_source=object(),
        out=lines.append,
        clock=lambda: 0.0,
    )
    assert calls == ["issues", "evidence", "keyword", "vectors"]
    assert [step.name for step in report.steps] == calls
    assert len(lines) == 4
    assert lines[0].startswith("issues: inserted=1 ")
    assert all("seconds=" in line and "=" in line for line in lines)
    assert all(" " in line for line in lines)


@pytest.mark.parametrize("target", ["issues", "evidence", "keyword", "vectors"])
def test_update_stops_at_every_step_with_a_continuation_message(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(update, "GraphQLClient", lambda token: object())
    monkeypatch.setattr(
        update,
        "IngestService",
        _IssueService(calls, target == "issues"),
    )
    monkeypatch.setattr(
        update,
        "EvidenceFetchService",
        _EvidenceService(calls, target == "evidence"),
    )
    monkeypatch.setattr(
        update,
        "_keyword_step",
        _step_stub("keyword", calls, target == "keyword"),
    )
    monkeypatch.setattr(
        update,
        "_vector_step",
        _step_stub("vectors", calls, target == "vectors"),
    )
    lines: list[str] = []
    with pytest.raises(update.UpdateStopped) as caught:
        update.update_repository(
            "astral-sh/uv",
            settings=_settings_for_update(),
            engine=_unused_engine(),
            token="test-token",
            issue_source=object(),
            evidence_source=object(),
            out=lines.append,
            clock=lambda: 0.0,
        )
    message = str(caught.value)
    assert f"update stopped at {target}" in message
    assert "still usable: completed steps" in message
    assert "rerun: uv run python -m issuesense update astral-sh/uv" in message
    order = ["issues", "evidence", "keyword", "vectors"]
    assert calls == order[: order.index(target) + 1]
    assert len(lines) == order.index(target)


def test_update_requires_a_token_before_any_step(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called: list[object] = []

    def no_token() -> str:
        raise AuthenticationError(
            "GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login"
        )

    monkeypatch.setattr("issuesense.github.client.resolve_github_token", no_token)
    monkeypatch.setattr(
        "issuesense.update.update_repository",
        lambda *args, **kwargs: called.append((args, kwargs)),
    )
    assert cli.main(["update", "astral-sh/uv"]) == 1
    captured = capsys.readouterr()
    assert called == []
    assert "GITHUB_TOKEN" in captured.err
    assert "issues:" not in captured.out


def test_update_skips_vectors_without_models_and_names_the_download_command(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    completed: list[str] = []
    report = update._vector_step(
        _unused_engine(),
        "astral-sh/uv",
        None,
        tmp_path / "missing-models",
        None,
        out=lines.append,
        clock=lambda: 0.0,
        completed=completed,
    )
    assert report.skipped is True
    assert "skipped=1" in lines[0]
    assert "uv run python -m issuesense.embeddings download" in lines[0]
    assert "seconds=0.000" in lines[0]


def test_keyword_step_reuses_a_current_index(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"builds": 0}

    def load(*args: object, **kwargs: object) -> SimpleNamespace:
        if state["builds"] == 0:
            raise IssueSenseError("missing index")
        return SimpleNamespace(numbers=(1, 2, 3))

    def build(*args: object, **kwargs: object) -> dict[str, object]:
        state["builds"] += 1
        return {"issue_count": 3}

    monkeypatch.setattr(update, "load_final_setting", lambda: (0, object()))
    monkeypatch.setattr(update, "load_search_index", load)
    monkeypatch.setattr(update, "build_search_index", build)
    lines: list[str] = []
    completed: list[str] = []
    first = update._keyword_step(
        _unused_engine(),
        "astral-sh/uv",
        None,
        out=lines.append,
        clock=lambda: 0.0,
        completed=completed,
    )
    second = update._keyword_step(
        _unused_engine(),
        "astral-sh/uv",
        None,
        out=lines.append,
        clock=lambda: 0.0,
        completed=completed,
    )
    assert state["builds"] == 1
    assert dict(first.numbers)["changed"] == 1
    assert dict(second.numbers)["changed"] == 0


def test_vector_step_reuses_a_current_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "_dense_index_is_current", lambda *args: (True, 2, 2))
    monkeypatch.setattr(
        "issuesense.embeddings.registry.verify_model_files",
        lambda *args: (),
    )
    lines: list[str] = []
    completed: list[str] = []
    report = update._vector_step(
        _unused_engine(),
        "astral-sh/uv",
        None,
        Path("/tmp/not-used-models"),
        None,
        out=lines.append,
        clock=lambda: 0.0,
        completed=completed,
    )
    assert dict(report.numbers)["changed"] == 0
    assert "skipped" not in lines[0]
    assert "seconds=0.000" in lines[0]


def test_update_runs_with_stub_github_sources_and_then_skips_unchanged_indexes(
    clean_db: Engine,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    settings = replace(test_settings, allowed_repositories=("owner/repo",))
    issue = make_issue(
        node_id="I_issue_1",
        number=1,
        url="https://github.com/owner/repo/issues/1",
    )
    baseline_source = StubSource([issue], repo_name="owner/repo")
    IngestService(clean_db, baseline_source, settings).ingest("owner/repo", full=True)
    issue_source = StubSource([issue], repo_name="owner/repo")
    evidence_source = FakeEvidenceSource([_raw_issue(1)])
    lines: list[str] = []
    first = update.update_repository(
        "owner/repo",
        settings=settings,
        engine=clean_db,
        token="test-token",
        issue_source=issue_source,
        evidence_source=evidence_source,
        keyword_index_root=tmp_path / "keyword",
        vector_index_root=tmp_path / "vectors",
        models_dir=tmp_path / "models",
        out=lines.append,
    )
    assert [step.name for step in first.steps] == ["issues", "evidence", "keyword", "vectors"]
    assert first.steps[1].numbers[0] == ("selected", 1)
    assert first.steps[2].numbers[1] == ("changed", 1)
    keyword_manifest = tmp_path / "keyword" / "owner__repo" / "manifest.json"
    assert keyword_manifest.is_file()
    before = keyword_manifest.stat().st_mtime_ns
    with Session(clean_db) as session:
        assert session.scalar(select(func.count()).select_from(Issue)) == 1
        assert session.scalar(select(func.count()).select_from(IssueEvidenceState)) == 1
    lines.clear()
    second = update.update_repository(
        "owner/repo",
        settings=settings,
        engine=clean_db,
        token="test-token",
        issue_source=issue_source,
        evidence_source=evidence_source,
        keyword_index_root=tmp_path / "keyword",
        vector_index_root=tmp_path / "vectors",
        models_dir=tmp_path / "models",
        out=lines.append,
    )
    assert second.steps[1].numbers[0] == ("selected", 0)
    assert second.steps[2].numbers[1] == ("changed", 0)
    assert keyword_manifest.stat().st_mtime_ns == before
