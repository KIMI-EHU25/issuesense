"""One-command local update: issues, evidence, keyword index and vectors."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.config import Settings
from issuesense.errors import ConfigurationError, IssueSenseError
from issuesense.evaluation.final_setting import load_final_setting
from issuesense.evaluation.search import (
    INDEX_ROOT,
    build_search_index,
    load_search_index,
)
from issuesense.evidence.fetch import EvidenceFetchService
from issuesense.github.client import GraphQLClient
from issuesense.github.evidence_source import GraphQLEvidenceSource
from issuesense.github.source import GitHubSource
from issuesense.ingest import IngestResult, IngestService
from issuesense.models import EmbeddingIndex, Repository
from issuesense.safe_output import describe_failure

DOWNLOAD_COMMAND = "uv run python -m issuesense.embeddings download"


@dataclass(frozen=True)
class StepReport:
    """The numeric result of one completed update step."""

    name: str
    seconds: float
    numbers: tuple[tuple[str, int], ...] = ()
    note: str | None = None
    skipped: bool = False

    def line(self) -> str:
        fields = " ".join(f"{key}={value}" for key, value in self.numbers)
        parts = [f"{self.name}:"]
        if fields:
            parts.append(fields)
        if self.skipped:
            parts.append("skipped=1")
        parts.append(f"seconds={self.seconds:.3f}")
        if self.note:
            parts.append(self.note)
        return " ".join(parts)


@dataclass(frozen=True)
class UpdateReport:
    repository: str
    steps: tuple[StepReport, ...]


class UpdateStopped(IssueSenseError):
    """A step failed; the message names what completed and how to continue."""


def _issue_numbers(result: IngestResult) -> tuple[tuple[str, int], ...]:
    return (
        ("inserted", result.inserted),
        ("updated", result.updated),
        ("unchanged", result.unchanged),
        ("errors", result.error_count),
        ("retries", result.retry_count),
        ("api_points", result.api_points_used),
        ("total", int(result.upstream_total_end or 0)),
    )


def _evidence_numbers(result: Any) -> tuple[tuple[str, int], ...]:
    return (
        ("selected", int(result.selected)),
        ("complete", int(result.complete)),
        ("incomplete", int(result.incomplete)),
        ("failed", int(result.failed)),
        ("retries", int(result.retry_count)),
        ("api_points", int(result.api_points_used)),
        ("interrupted", int(bool(result.interrupted))),
    )


def _stop(
    repository: str,
    step: str,
    detail: str,
    completed: Sequence[str],
    search_usability: str,
) -> UpdateStopped:
    kept = ", ".join(completed) if completed else "none"
    return UpdateStopped(
        f"update stopped at {step}: {detail}. "
        f"search now: {search_usability}. "
        f"completed steps: {kept}; the database is intact. "
        "Completed steps are safe to repeat. Fix the cause, then rerun: "
        f"uv run python -m issuesense update {repository}"
    )


def _keyword_step(
    engine: Engine,
    repository: str,
    index_root: Path | None,
    *,
    out: Callable[[str], None],
    clock: Callable[[], float],
    completed: list[str],
) -> StepReport:
    started = clock()
    try:
        _, setting = load_final_setting()
        root = index_root if index_root is not None else INDEX_ROOT
        try:
            loaded = load_search_index(engine, repository, setting, index_root=root)
            report = StepReport(
                "keyword",
                clock() - started,
                (("issues", len(loaded.numbers)), ("changed", 0)),
            )
        except IssueSenseError:
            manifest = build_search_index(engine, repository, setting, index_root=root)
            report = StepReport(
                "keyword",
                clock() - started,
                (("issues", int(manifest["issue_count"])), ("changed", 1)),
            )
    except Exception:
        raise
    out(report.line())
    completed.append("keyword")
    return report


def _detail(exc: BaseException) -> str:
    return describe_failure(exc)


def _search_usability(
    engine: Engine,
    repository: str,
    *,
    keyword_index_root: Path | None,
    vector_index_root: Path | None,
    models_dir: Path | None,
) -> str:
    """Check the real indexes and model files instead of inferring from completed steps."""

    from issuesense.embeddings.__main__ import final_dense_setting
    from issuesense.embeddings.registry import get_models_dir, verify_model_files
    from issuesense.retrieval.bm25 import BM25Retriever

    try:
        keyword = BM25Retriever(
            engine,
            index_root=keyword_index_root or INDEX_ROOT,
        ).readiness(repository)
        keyword_phrase = (
            "Keyword Search is ready"
            if keyword.status.value == "ready"
            else f"Keyword Search is not ready ({keyword.status.value})"
        )
    except Exception:
        keyword_phrase = "Keyword Search readiness could not be checked"
    try:
        setting = final_dense_setting()
        dense_current, _issue_count, _text_count = _dense_index_is_current(
            engine,
            repository,
            setting,
            vector_index_root,
        )
        try:
            verify_model_files(models_dir or get_models_dir(), setting.model_spec)
            model_present = True
        except (OSError, IssueSenseError):
            model_present = False
        if not model_present:
            dense_phrase = "Semantic Search is not ready (model missing)"
        elif not dense_current:
            dense_phrase = "Semantic Search is not ready (index not current)"
        else:
            dense_phrase = "Semantic Search is ready"
    except Exception:
        dense_phrase = "Semantic Search readiness could not be checked"
    return f"{keyword_phrase}; {dense_phrase}"


def _dense_index_is_current(
    engine: Engine,
    repository: str,
    setting: Any,
    index_root: Path | None,
) -> tuple[bool, int, int]:
    from issuesense.embeddings.index import dense_index_config, load_dense_index
    from issuesense.embeddings.product import (
        PRODUCT_INDEX_ROOT,
        current_snapshot_texts,
        product_index_root,
    )
    from issuesense.evaluation.search import content_fingerprint_repository

    config = dense_index_config(setting, setting.model_spec)
    root = product_index_root(
        repository,
        index_root if index_root is not None else PRODUCT_INDEX_ROOT,
    )
    try:
        index = load_dense_index(root, config)
    except IssueSenseError:
        return False, 0, 0
    current = current_snapshot_texts(engine, repository)
    if set(index.text_digests) != {item.digest for item in current}:
        return False, 0, 0
    fingerprint = content_fingerprint_repository(engine, repository).fingerprint
    with Session(engine) as session:
        row = session.scalar(
            select(EmbeddingIndex)
            .join(Repository, Repository.id == EmbeddingIndex.repository_id)
            .where(
                Repository.owner == repository.split("/", 1)[0],
                Repository.name == repository.split("/", 1)[1],
                EmbeddingIndex.index_key == index.index_key,
            )
        )
    if (
        row is None
        or row.status != "ready"
        or row.content_fingerprint != fingerprint
        or int(row.dimensions) != int(config["dimensions"])
        or int(row.issue_count) != len(current)
    ):
        return False, 0, 0
    return True, len(current), len(index.text_digests)


def _vector_step(
    engine: Engine,
    repository: str,
    index_root: Path | None,
    models_dir: Path | None,
    device: str | None,
    *,
    out: Callable[[str], None],
    clock: Callable[[], float],
    completed: list[str],
) -> StepReport:
    from issuesense.embeddings.__main__ import final_dense_setting
    from issuesense.embeddings.product import current_snapshot_texts
    from issuesense.embeddings.registry import get_models_dir, verify_model_files
    from issuesense.embeddings.runtime import load_runtime, resolve_device

    started = clock()
    try:
        setting = final_dense_setting()
    except Exception:
        raise
    try:
        model_path = models_dir if models_dir is not None else get_models_dir()
        verify_model_files(model_path, setting.model_spec)
    except (OSError, IssueSenseError):
        report = StepReport(
            "vectors",
            clock() - started,
            note=f"download: {DOWNLOAD_COMMAND}",
            skipped=True,
        )
        out(report.line())
        completed.append("vectors")
        return report
    try:
        current, count, texts = _dense_index_is_current(engine, repository, setting, index_root)
        if current:
            report = StepReport(
                "vectors",
                clock() - started,
                (("issues", count), ("texts", texts), ("changed", 0)),
            )
            out(report.line())
            completed.append("vectors")
            return report

        from issuesense.embeddings.product import PRODUCT_INDEX_ROOT, build_product_dense

        previous_models_dir = os.environ.get("ISSUESENSE_MODELS_DIR")
        if models_dir is not None:
            os.environ["ISSUESENSE_MODELS_DIR"] = str(models_dir)
        try:
            runtime = load_runtime(setting.model_spec, device=resolve_device(device))
        finally:
            if previous_models_dir is None:
                os.environ.pop("ISSUESENSE_MODELS_DIR", None)
            else:
                os.environ["ISSUESENSE_MODELS_DIR"] = previous_models_dir
        snapshot = current_snapshot_texts(engine, repository)
        lengths = runtime.token_lengths([item.text for item in snapshot])
        lengths_by_digest = {
            item.digest: int(length) for item, length in zip(snapshot, lengths, strict=True)
        }

        def embed(batch: Sequence[str]) -> Any:
            return runtime.embed(
                batch,
                budget=setting.budget,
                batch_size=min(8, len(batch) or 1),
            )

        result = build_product_dense(
            engine,
            repository,
            setting,
            embed,
            index_root=index_root or PRODUCT_INDEX_ROOT,
            batch_size=8,
            sort_key=lengths_by_digest.__getitem__,
        )
        report = StepReport(
            "vectors",
            clock() - started,
            (
                ("issues", int(result.issue_count)),
                ("texts", int(result.unique_texts)),
                ("new_texts", int(result.new_or_changed_texts)),
                ("reused_texts", int(result.reused_texts)),
                ("rows", int(result.db_rows_written)),
                ("changed", int(not result.already_complete or result.db_rows_written > 0)),
            ),
        )
    except Exception:
        raise
    out(report.line())
    completed.append("vectors")
    return report


def update_repository(
    repository: str,
    *,
    settings: Settings,
    engine: Engine,
    token: str,
    issue_source: Any | None = None,
    evidence_source: Any | None = None,
    keyword_index_root: Path | None = None,
    vector_index_root: Path | None = None,
    models_dir: Path | None = None,
    device: str | None = None,
    out: Callable[[str], None] = print,
    clock: Callable[[], float] = time.perf_counter,
) -> UpdateReport:
    """Refresh one repository in order and report one numeric line per step."""

    if not settings.repository_is_allowed(repository):
        raise ConfigurationError("Repository is not in the configured allow-list")
    if not token.strip():
        raise ConfigurationError(
            "GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login"
        )

    client = GraphQLClient(token)
    issue_source = issue_source if issue_source is not None else GitHubSource(client)
    evidence_source = (
        evidence_source if evidence_source is not None else GraphQLEvidenceSource(client)
    )
    completed: list[str] = []
    reports: list[StepReport] = []

    def usability() -> str:
        return _search_usability(
            engine,
            repository,
            keyword_index_root=keyword_index_root,
            vector_index_root=vector_index_root,
            models_dir=models_dir,
        )

    started = clock()
    try:
        result = IngestService(engine, issue_source, settings, usage=client).ingest(repository)
    except Exception as exc:
        raise _stop(repository, "issues", _detail(exc), completed, usability()) from exc
    issues = StepReport("issues", clock() - started, _issue_numbers(result))
    out(issues.line())
    reports.append(issues)
    if result.status != "completed" or result.error_count:
        raise _stop(
            repository,
            "issues",
            f"status={result.status} errors={result.error_count}",
            completed,
            usability(),
        )
    completed.append("issues")

    try:
        keyword = _keyword_step(
            engine,
            repository,
            keyword_index_root,
            out=out,
            clock=clock,
            completed=completed,
        )
    except Exception as exc:
        raise _stop(repository, "keyword", _detail(exc), completed, usability()) from exc
    reports.append(keyword)
    try:
        vectors = _vector_step(
            engine,
            repository,
            vector_index_root,
            models_dir,
            device,
            out=out,
            clock=clock,
            completed=completed,
        )
    except Exception as exc:
        raise _stop(repository, "vectors", _detail(exc), completed, usability()) from exc
    reports.append(vectors)

    started = clock()
    try:
        evidence_result = EvidenceFetchService(
            engine,
            evidence_source,
            usage=client,
        ).fetch(repository, retry_incomplete=True)
    except Exception as exc:
        raise _stop(repository, "evidence", _detail(exc), completed, usability()) from exc
    evidence = StepReport("evidence", clock() - started, _evidence_numbers(evidence_result))
    out(evidence.line())
    reports.append(evidence)
    if evidence_result.interrupted or evidence_result.incomplete or evidence_result.failed:
        raise _stop(
            repository,
            "evidence",
            f"interrupted={int(bool(evidence_result.interrupted))} "
            f"incomplete={evidence_result.incomplete} failed={evidence_result.failed}",
            completed,
            usability(),
        )
    completed.append("evidence")
    return UpdateReport(repository=repository, steps=tuple(reports))
