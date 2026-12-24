from __future__ import annotations

import hashlib
import multiprocessing
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from sqlalchemy import update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.contracts import IndexStatus
from issuesense.embeddings import __main__ as embeddings_main
from issuesense.embeddings.index import DenseIndexError, dense_index_config, index_directory
from issuesense.embeddings.product import build_product_dense, product_index_root
from issuesense.embeddings.runtime import ModelRuntime
from issuesense.models import EmbeddingIndex, Issue
from issuesense.retrieval import dense as dense_module
from issuesense.retrieval.dense import DenseRetriever
from tests.test_dense_readiness import _StubRuntime
from tests.test_embeddings_product import REPO, SETTING, _seed

ROOT = Path(__file__).parent.parent


def _hash_vectors(texts: Sequence[str]) -> np.ndarray:
    rows = []
    for text in texts:
        value = np.zeros(SETTING.model_spec.dimensions, dtype=np.float32)
        value[int(hashlib.sha256(text.encode()).hexdigest(), 16) % len(value)] = 1.0
        rows.append(value)
    return np.stack(rows)


def _stub_retriever(engine: Engine, root: Path, monkeypatch: pytest.MonkeyPatch) -> DenseRetriever:
    monkeypatch.setattr(dense_module, "verify_model_files", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        dense_module,
        "load_runtime",
        lambda spec, *, device=None: cast(ModelRuntime, _StubRuntime()),
    )
    return DenseRetriever(
        engine,
        SETTING,
        index_root=product_index_root(REPO, root),
        models_dir=root,
        device="cpu",
    )


def _failing_embedder(fail_on: int = 1) -> Callable[[Sequence[str]], np.ndarray]:
    calls = 0

    def fail(batch: Sequence[str]) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == fail_on:
            raise RuntimeError("simulated interruption")
        return _hash_vectors(batch)

    return fail


def _change_title(engine: Engine, title: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            update(Issue)
            .where(Issue.number == 1)
            .values(title=title, content_digest=hashlib.sha256(title.encode()).hexdigest())
        )


def _blocking_build(
    database_url: str,
    root_text: str,
    started: object,
    release: object,
) -> None:
    """Child-process build: announce the embed call and wait for release."""

    from issuesense.db import make_engine

    engine = make_engine(database_url)

    def embed(batch: Sequence[str]) -> np.ndarray:
        started.set()  # type: ignore[attr-defined]
        if not release.wait(60):  # type: ignore[attr-defined]
            raise RuntimeError("parent did not release the build")
        return _hash_vectors(batch)

    try:
        build_product_dense(
            engine,
            REPO,
            SETTING,
            embed,
            index_root=Path(root_text),
            batch_size=1,
        )
    finally:
        engine.dispose()


def _status_output(
    engine: Engine,
    test_settings: object,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    from issuesense.config import Settings

    assert isinstance(test_settings, Settings)
    settings = replace(
        test_settings,
        database_url=engine.url.render_as_string(hide_password=False),
        allowed_repositories=(REPO,),
    )
    monkeypatch.setattr(embeddings_main, "load_settings", lambda: settings)
    monkeypatch.setattr(embeddings_main, "final_dense_setting", lambda: SETTING)
    monkeypatch.setattr(embeddings_main, "verify_model_files", lambda *args, **kwargs: ())
    return str(
        embeddings_main.main(["status", "--index-root", str(root), "--models-dir", str(root)])
    )


def test_stopped_first_build_is_missing_not_forever_loading(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_product_dense(
            clean_db,
            REPO,
            SETTING,
            _failing_embedder(2),
            index_root=root,
            batch_size=1,
        )
    with Session(clean_db) as session:
        assert session.query(EmbeddingIndex).one().status == "building"
    config = dense_index_config(SETTING, SETTING.model_spec)
    directory = index_directory(product_index_root(REPO, root), config)
    assert (directory / "BUILDING.json").is_file()
    assert not (directory / "manifest.json").exists()

    retriever = _stub_retriever(clean_db, root, monkeypatch)
    assert retriever.readiness(REPO).status is IndexStatus.MISSING
    assert retriever.wait_until_ready(REPO, timeout=1).status is IndexStatus.MISSING


def test_stopped_rebuild_is_incompatible_not_forever_loading(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    build_product_dense(clean_db, REPO, SETTING, _hash_vectors, index_root=root)
    _change_title(clean_db, "changed before a stopped rebuild")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_product_dense(
            clean_db, REPO, SETTING, _failing_embedder(), index_root=root, batch_size=1
        )
    with Session(clean_db) as session:
        assert session.query(EmbeddingIndex).one().status == "building"

    retriever = _stub_retriever(clean_db, root, monkeypatch)
    # The existing complete index is the old text set; the new digest is not
    # covered, so the worker must finish as incompatible, not stay loading.
    ready = retriever.wait_until_ready(REPO, timeout=20)
    assert ready.status is IndexStatus.INCOMPATIBLE


def test_stale_building_record_reuses_a_complete_index_that_still_fits(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    build_product_dense(clean_db, REPO, SETTING, _hash_vectors, index_root=root)
    with Session(clean_db) as session:
        row = session.query(EmbeddingIndex).one()
        row.status = "building"
        session.commit()
    retriever = _stub_retriever(clean_db, root, monkeypatch)
    ready = retriever.wait_until_ready(REPO, timeout=20)
    assert ready.status is IndexStatus.READY
    assert [item.issue.number for item in retriever.search(REPO, "alpha", limit=3).items] == [
        1,
        2,
        3,
    ]


def test_build_running_in_another_process_is_loading(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    build_product_dense(clean_db, REPO, SETTING, _hash_vectors, index_root=root)
    retriever = _stub_retriever(clean_db, root, monkeypatch)
    assert retriever.wait_until_ready(REPO, timeout=20).status is IndexStatus.READY
    _change_title(clean_db, "changed while another process rebuilds")

    context = multiprocessing.get_context("spawn")
    started = context.Event()
    release = context.Event()
    process = context.Process(
        target=_blocking_build,
        args=(
            clean_db.url.render_as_string(hide_password=False),
            str(root),
            started,
            release,
        ),
    )
    process.start()
    try:
        assert started.wait(60)
        # The rebuild process set the database row to building and holds the
        # directory lock while its embed is blocked.
        assert retriever.readiness(REPO).status is IndexStatus.LOADING
        with Session(clean_db) as session:
            assert session.query(EmbeddingIndex).one().status == "building"
        release.set()
        process.join(60)
        assert process.exitcode == 0
        assert retriever.wait_until_ready(REPO, timeout=20).status is IndexStatus.READY
    finally:
        release.set()
        if process.is_alive():
            process.join(30)


def test_status_after_stopped_first_build_says_to_run_build(
    clean_db: Engine,
    tmp_path: Path,
    test_settings: object,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_product_dense(
            clean_db,
            REPO,
            SETTING,
            _failing_embedder(2),
            index_root=root,
            batch_size=1,
        )
    _status_output(clean_db, test_settings, root, monkeypatch)
    output = capsys.readouterr().out
    assert f"{REPO}: missing" in output
    assert f"python -m issuesense.embeddings build {REPO}" in output


def test_status_after_stopped_rebuild_says_to_run_build(
    clean_db: Engine,
    tmp_path: Path,
    test_settings: object,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    build_product_dense(clean_db, REPO, SETTING, _hash_vectors, index_root=root)
    _change_title(clean_db, "changed before stopped status rebuild")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_product_dense(
            clean_db, REPO, SETTING, _failing_embedder(), index_root=root, batch_size=1
        )
    _status_output(clean_db, test_settings, root, monkeypatch)
    output = capsys.readouterr().out
    assert f"{REPO}: incompatible" in output
    assert f"python -m issuesense.embeddings build {REPO}" in output


def test_load_worker_checks_content_again_after_model_loading(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(clean_db)
    root = tmp_path / "product"
    build_product_dense(clean_db, REPO, SETTING, _hash_vectors, index_root=root)
    started = threading.Event()
    release = threading.Event()

    def load_after_release(spec: object, *, device: str | None = None) -> ModelRuntime:
        started.set()
        assert release.wait(10)
        return cast(ModelRuntime, _StubRuntime())

    monkeypatch.setattr(dense_module, "verify_model_files", lambda *args, **kwargs: ())
    monkeypatch.setattr(dense_module, "load_runtime", load_after_release)
    retriever = DenseRetriever(
        clean_db,
        SETTING,
        index_root=product_index_root(REPO, root),
        models_dir=root,
        device="cpu",
    )
    assert retriever.readiness(REPO).status is IndexStatus.LOADING
    assert started.wait(5)
    # The first worker fingerprint check is already past; change the content
    # while the model load is blocked so only the second check can notice it.
    _change_title(clean_db, "changed while the model was loading")
    release.set()
    deadline = time.monotonic() + 10
    while REPO in retriever._loading and time.monotonic() < deadline:
        time.sleep(0.01)
    assert REPO not in retriever._loading
    assert retriever._ready.get(REPO) is None
    assert retriever._failures[REPO].status is IndexStatus.INCOMPATIBLE


def test_product_build_refuses_content_changed_during_embedding(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(clean_db)
    changed = False

    def embed(batch: Sequence[str]) -> np.ndarray:
        nonlocal changed
        if not changed:
            changed = True
            _change_title(clean_db, "changed while the product build was embedding")
        return _hash_vectors(batch)

    with pytest.raises(DenseIndexError, match="content changed"):
        build_product_dense(
            clean_db, REPO, SETTING, embed, index_root=tmp_path / "product", batch_size=2
        )
    with Session(clean_db) as session:
        assert session.query(EmbeddingIndex).one().status == "building"
