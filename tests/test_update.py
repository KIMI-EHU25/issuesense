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
from issuesense.errors import AuthenticationError, ConfigurationError, IssueSenseError
from issuesense.ingest import IngestService
from issuesense.models import EmbeddingIndex, Issue, IssueEvidenceState
from tests.factories import T4, make_issue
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
    def __init__(
        self,
        calls: list[str],
        fail: bool,
        result: SimpleNamespace | None = None,
    ) -> None:
        self.calls = calls
        self.fail = fail
        self.result = result if result is not None else _ingest_ok()

    def __call__(self, *args: object, **kwargs: object) -> _IssueService:
        self.calls.append("issues")
        return self

    def ingest(self, repository: str) -> SimpleNamespace:
        if self.fail:
            raise IssueSenseError("issues failed")
        return self.result


class _EvidenceService:
    def __init__(
        self,
        calls: list[str],
        fail: bool,
        result: SimpleNamespace | None = None,
    ) -> None:
        self.calls = calls
        self.fail = fail
        self.result = result if result is not None else _evidence_ok()

    def __call__(self, *args: object, **kwargs: object) -> _EvidenceService:
        return self

    def fetch(self, repository: str, *, retry_incomplete: bool = False) -> SimpleNamespace:
        assert retry_incomplete is True
        self.calls.append("evidence")
        if self.fail:
            raise IssueSenseError("evidence failed")
        return self.result


def _with_changes(result: SimpleNamespace, **changes: object) -> SimpleNamespace:
    values = vars(result).copy()
    values.update(changes)
    return SimpleNamespace(**values)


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
    assert calls == ["issues", "keyword", "vectors", "evidence"]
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
    assert "search now:" in message
    assert "Keyword Search" in message
    assert "Semantic Search" in message
    assert "rerun: uv run python -m issuesense update astral-sh/uv" in message
    order = ["issues", "keyword", "vectors", "evidence"]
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
    assert [step.name for step in first.steps] == ["issues", "keyword", "vectors", "evidence"]
    assert first.steps[3].numbers[0] == ("selected", 1)
    assert first.steps[1].numbers[1] == ("changed", 1)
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
    assert second.steps[3].numbers[0] == ("selected", 0)
    assert second.steps[1].numbers[1] == ("changed", 0)
    assert keyword_manifest.stat().st_mtime_ns == before


def test_update_rejects_an_empty_token_before_any_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _patch_success(monkeypatch, calls)
    with pytest.raises(ConfigurationError):
        update.update_repository(
            "astral-sh/uv",
            settings=_settings_for_update(),
            engine=_unused_engine(),
            token="   ",
            out=lambda _line: None,
        )
    assert calls == []


def test_update_rejects_a_repository_that_is_not_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _patch_success(monkeypatch, calls)
    with pytest.raises(ConfigurationError):
        update.update_repository(
            "owner/not-allowed",
            settings=_settings_for_update(),
            engine=_unused_engine(),
            token="test-token",
            out=lambda _line: None,
        )
    assert calls == []


@pytest.mark.parametrize(
    "result",
    [
        _with_changes(_ingest_ok(), error_count=1),
        _with_changes(_ingest_ok(), status="incomplete"),
    ],
    ids=["errors", "not-completed"],
)
def test_update_does_not_ignore_errors_from_the_issues_step(
    monkeypatch: pytest.MonkeyPatch,
    result: SimpleNamespace,
) -> None:
    calls: list[str] = []
    _patch_success(monkeypatch, calls)
    monkeypatch.setattr(update, "IngestService", _IssueService(calls, False, result))
    with pytest.raises(update.UpdateStopped) as caught:
        update.update_repository(
            "astral-sh/uv",
            settings=_settings_for_update(),
            engine=_unused_engine(),
            token="test-token",
            issue_source=object(),
            evidence_source=object(),
            out=lambda _line: None,
        )
    assert "update stopped at issues" in str(caught.value)
    assert "keyword" not in calls


@pytest.mark.parametrize(
    "result",
    [
        _with_changes(_evidence_ok(), interrupted=True),
        _with_changes(_evidence_ok(), incomplete=1),
        _with_changes(_evidence_ok(), failed=1),
    ],
    ids=["interrupted", "incomplete", "failed"],
)
def test_update_does_not_ignore_a_nonclean_evidence_result(
    monkeypatch: pytest.MonkeyPatch,
    result: SimpleNamespace,
) -> None:
    calls: list[str] = []
    _patch_success(monkeypatch, calls)
    monkeypatch.setattr(update, "EvidenceFetchService", _EvidenceService(calls, False, result))
    with pytest.raises(update.UpdateStopped) as caught:
        update.update_repository(
            "astral-sh/uv",
            settings=_settings_for_update(),
            engine=_unused_engine(),
            token="test-token",
            issue_source=object(),
            evidence_source=object(),
            out=lambda _line: None,
        )
    assert "update stopped at evidence" in str(caught.value)
    assert calls == ["issues", "keyword", "vectors", "evidence"]


def test_update_does_not_print_the_text_of_an_unknown_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _patch_success(monkeypatch, calls)
    secret = "https://user:super-secret@example.invalid/index"

    def exploding_issue_service(*args: object, **kwargs: object) -> object:
        raise RuntimeError(secret)

    monkeypatch.setattr(update, "IngestService", exploding_issue_service)
    with pytest.raises(update.UpdateStopped) as caught:
        update.update_repository(
            "astral-sh/uv",
            settings=_settings_for_update(),
            engine=_unused_engine(),
            token="test-token",
            issue_source=object(),
            evidence_source=object(),
            out=lambda _line: None,
        )
    assert "RuntimeError" in str(caught.value)
    assert secret not in str(caught.value)


def _ready_dense(root: Path, clean_db: Engine) -> object:
    from issuesense.embeddings.product import build_product_dense
    from issuesense.embeddings.registry import DENSE_SETTINGS
    from tests.test_embeddings_product import _embedder, _seed

    _seed(clean_db)
    setting = DENSE_SETTINGS[0]
    embed, _calls = _embedder()
    build_product_dense(clean_db, "org/repo", setting, embed, index_root=root, batch_size=2)
    return setting


def test_vectors_of_old_texts_are_not_accepted_as_current(
    clean_db: Engine,
    tmp_path: Path,
) -> None:
    from sqlalchemy import update as sql_update

    root = tmp_path / "vectors"
    setting = _ready_dense(root, clean_db)
    assert update._dense_index_is_current(clean_db, "org/repo", setting, root)[0] is True
    with clean_db.begin() as connection:
        connection.execute(sql_update(Issue).where(Issue.number == 1).values(title="alpha changed"))
    assert update._dense_index_is_current(clean_db, "org/repo", setting, root)[0] is False


def test_an_embedding_index_row_that_is_not_ready_is_not_current(
    clean_db: Engine,
    tmp_path: Path,
) -> None:
    from sqlalchemy import update as sql_update

    root = tmp_path / "vectors"
    setting = _ready_dense(root, clean_db)
    with clean_db.begin() as connection:
        connection.execute(sql_update(EmbeddingIndex).values(status="building"))
    assert update._dense_index_is_current(clean_db, "org/repo", setting, root)[0] is False


def test_after_an_issue_change_a_stop_in_evidence_reports_keyword_search_ready(
    clean_db: Engine,
    test_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from issuesense.evaluation.final_setting import load_final_setting
    from issuesense.evaluation.search import build_search_index

    settings = replace(test_settings, allowed_repositories=("owner/repo",))
    issue = make_issue(node_id="I_readiness_1", number=1)
    IngestService(clean_db, StubSource([issue]), settings).ingest("owner/repo", full=True)
    build_search_index(
        clean_db,
        "owner/repo",
        load_final_setting()[1],
        index_root=tmp_path / "keyword",
    )
    changed = replace(issue, title="Changed title", updated_at=T4)
    monkeypatch.setattr(update, "EvidenceFetchService", _EvidenceService([], True))
    with pytest.raises(update.UpdateStopped) as caught:
        update.update_repository(
            "owner/repo",
            settings=settings,
            engine=clean_db,
            token="test-token",
            issue_source=StubSource([changed], repo_name="owner/repo"),
            evidence_source=object(),
            keyword_index_root=tmp_path / "keyword",
            vector_index_root=tmp_path / "vectors",
            models_dir=tmp_path / "missing-models",
            out=lambda _line: None,
        )
    message = str(caught.value)
    assert "update stopped at evidence" in message
    assert "Keyword Search is ready" in message


@pytest.mark.parametrize(
    ("index_current", "model_present", "expected"),
    [
        (True, True, "Semantic Search is ready"),
        (True, False, "Semantic Search is not ready (model missing)"),
        (False, True, "Semantic Search is not ready (index not current)"),
    ],
)
def test_stop_message_needs_a_current_index_and_the_model_files(
    monkeypatch: pytest.MonkeyPatch, index_current: bool, model_present: bool, expected: str
) -> None:
    class _ReadyBM25:
        def readiness(self, repository: str) -> SimpleNamespace:
            return SimpleNamespace(status=SimpleNamespace(value="ready"))

    monkeypatch.setattr(
        "issuesense.retrieval.bm25.BM25Retriever",
        lambda *args, **kwargs: _ReadyBM25(),
    )
    monkeypatch.setattr(update, "_dense_index_is_current", lambda *args: (index_current, 2, 2))

    def verify(*args: object) -> tuple[()]:
        if not model_present:
            raise IssueSenseError("model directory is missing")
        return ()

    monkeypatch.setattr("issuesense.embeddings.registry.verify_model_files", verify)
    message = update._search_usability(
        _unused_engine(),
        "astral-sh/uv",
        keyword_index_root=Path("/tmp/not-used-keyword"),
        vector_index_root=Path("/tmp/not-used-vectors"),
        models_dir=Path("/tmp/not-used-models"),
    )
    assert message.endswith("; " + expected)
    assert "loading" not in message
