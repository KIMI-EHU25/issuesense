from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_dataset  # type: ignore[import-not-found]  # noqa: E402

from issuesense.evaluation.dataset import (  # noqa: E402
    EvaluationDataset,
    dataset_to_json,
    load_dataset,
)

DEV = ROOT / "eval" / "datasets" / "dev-v1.json"


def _dev() -> EvaluationDataset:
    return load_dataset(DEV)


def test_select_repositories_is_exactly_dev_v1() -> None:
    dataset = _dev()
    selected = r6_dataset.select_repositories(dataset, ["astral-sh/uv", "astral-sh/ruff"])
    assert dataset_to_json(selected) == json.loads(DEV.read_text())
    assert len(selected.queries) == 439
    assert len(selected.excluded_sources) == 23
    summary = r6_dataset.dataset_summary(selected)
    assert summary["excluded_sources_total"] == 23
    assert summary["excluded_sources_by_reason"] == {"no_earlier_cluster_member": 23}
    assert summary["clusters"] == 316
    assert summary["queries"] == 439
    assert summary["link_accounting"]["all_links"] == 1562
    assert summary["link_accounting"]["used_edges"] == 462


def test_select_single_repository_recomputes_scoped_counts() -> None:
    dataset = _dev()
    only_uv = r6_dataset.select_repositories(dataset, ["astral-sh/uv"])
    assert {query.repository for query in only_uv.queries} == {"astral-sh/uv"}
    assert len(only_uv.queries) == 212
    assert {str(item["repository"]) for item in only_uv.excluded_sources} == {"astral-sh/uv"}
    assert r6_dataset.dataset_summary(only_uv)["excluded_sources_total"] > 0


def test_dataset_hash_roundtrip_and_refusals(tmp_path: Path) -> None:
    dataset = _dev()
    output = tmp_path / "dataset.json"
    digest = r6_dataset.write_frozen_dataset(dataset, output)
    assert r6_dataset.load_frozen_dataset(output).queries == dataset.queries
    assert digest == __import__("hashlib").sha256(output.read_bytes()).hexdigest()

    missing = tmp_path / "no_hash.json"
    missing.write_bytes(output.read_bytes())
    with pytest.raises(r6_dataset.R6DatasetError, match="hash record"):
        r6_dataset.load_frozen_dataset(missing)

    output.write_bytes(output.read_bytes() + b"\n")
    with pytest.raises(r6_dataset.R6DatasetError, match="hash"):
        r6_dataset.load_frozen_dataset(output)


def test_dataset_cli_refuses_final_repository_before_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    called = False

    def fail_engine(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True
        raise AssertionError("database must not be opened")

    monkeypatch.setattr(r6_dataset, "make_engine", fail_engine)
    with pytest.raises(r6_dataset.R6FreezeError, match="protocol freeze"):
        r6_dataset.main(
            [
                *("--repositories", "microsoft/playwright", "--output", str(tmp_path / "x.json")),
                *("--protocol-freeze", str(tmp_path / "missing.json")),
            ]
        )
    assert not called
