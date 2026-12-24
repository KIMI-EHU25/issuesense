from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.engine import Engine

from issuesense.contracts import (
    IndexStatus,
    RetrieverName,
    RetrieverUnavailableError,
)
from issuesense.embeddings.index import dense_index_config, index_directory
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.retrieval import dense as dense_module
from issuesense.retrieval.dense import DenseRetriever
from issuesense.retrieval.hybrid import HybridRetriever
from tests.contract_fakes import FIXTURE_REPOSITORY, FakeRetriever

REPO = "org/repo"
SETTING = DENSE_SETTINGS[0]


def _ready_dense(engine: Engine, root: Path, monkeypatch: pytest.MonkeyPatch) -> DenseRetriever:
    monkeypatch.setattr(dense_module, "verify_model_files", lambda *args, **kwargs: ())
    retriever = DenseRetriever(engine, SETTING, index_root=root, models_dir=root)
    return retriever


def test_dense_readiness_model_missing_missing_loading_incompatible(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A missing model directory is reported before any index/DB lookup.
    missing_model = DenseRetriever(
        clean_db,
        SETTING,
        index_root=tmp_path / "idx",
        models_dir=tmp_path / "no_models",
    )
    assert missing_model.readiness(REPO).status is IndexStatus.MODEL_MISSING

    retriever = _ready_dense(clean_db, tmp_path / "idx", monkeypatch)
    assert retriever.readiness(REPO).status is IndexStatus.MISSING

    directory = index_directory(tmp_path / "idx", dense_index_config(SETTING, SETTING.model_spec))
    directory.mkdir(parents=True)
    (directory / "BUILDING.json").write_text("{}\n")
    # A marker with no held build lock is a stopped build, not live loading.
    assert retriever.readiness(REPO).status is IndexStatus.MISSING

    (directory / "manifest.json").write_text("{}\n")
    assert retriever.readiness(REPO).status is IndexStatus.INCOMPATIBLE
    ready = retriever.readiness(REPO)
    with pytest.raises(RetrieverUnavailableError):
        retriever.search(REPO, "any query", limit=10)
    assert ready.status is IndexStatus.INCOMPATIBLE


def test_dense_without_a_configured_models_folder_is_model_missing(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ISSUESENSE_MODELS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    retriever = DenseRetriever(clean_db, SETTING, index_root=tmp_path / "idx")
    assert retriever.readiness(REPO).status is IndexStatus.MODEL_MISSING
    with pytest.raises(RetrieverUnavailableError):
        retriever.search(REPO, "any query", limit=10)


def test_hybrid_readiness_propagates_component_and_ready_shape() -> None:
    dense = FakeRetriever(name=RetrieverName.DENSE)
    bm25 = FakeRetriever(name=RetrieverName.BM25)
    hybrid = HybridRetriever(dense, bm25)
    ready = hybrid.readiness(FIXTURE_REPOSITORY)
    assert ready.status is IndexStatus.READY
    assert ready.retriever is RetrieverName.HYBRID
    assert ready.index_id and "hybrid:" in ready.index_id
    assert hybrid.name is RetrieverName.HYBRID

    missing = HybridRetriever(
        FakeRetriever(name=RetrieverName.DENSE, status=IndexStatus.MISSING), bm25
    )
    assert missing.readiness(FIXTURE_REPOSITORY).status is IndexStatus.MISSING
    with pytest.raises(RetrieverUnavailableError):
        missing.search(FIXTURE_REPOSITORY, "x", limit=10)


def test_hybrid_search_uses_rrf_ranks_and_retriever_name() -> None:
    class RankedFake(FakeRetriever):
        pass

    dense = FakeRetriever(name=RetrieverName.DENSE)
    bm25 = FakeRetriever(name=RetrieverName.BM25)
    result = HybridRetriever(dense, bm25).search(FIXTURE_REPOSITORY, "anything", limit=3)
    assert len(result.items) == 3
    assert [item.rank for item in result.items] == [1, 2, 3]
    assert {item.retriever for item in result.items} == {RetrieverName.HYBRID}
    assert result.index_id.startswith("hybrid:")
