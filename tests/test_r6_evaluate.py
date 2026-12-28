from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_dataset  # type: ignore[import-not-found]  # noqa: E402
import r6_evaluate  # type: ignore[import-not-found]  # noqa: E402

from issuesense.evaluation import dataset as dataset_module  # noqa: E402
from issuesense.evaluation.metrics import QueryOutcome  # noqa: E402

DEV = ROOT / "eval" / "datasets" / "dev-v1.json"


@pytest.fixture(autouse=True)
def _no_local_env_database_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """The unit tests must not depend on the local .env database names."""

    monkeypatch.setattr(
        r6_evaluate, "require_r6_database", lambda *args, **kwargs: "issuesense_eval"
    )


def _out(
    repository: str,
    number: int,
    rank: int | None,
    *,
    direct_rank: int | None = None,
    top10: tuple[int, ...] = (),
    cluster: int = 1,
    direct_earlier: bool = True,
) -> QueryOutcome:
    return QueryOutcome(
        repository=repository,
        issue_number=number,
        cluster_id=cluster,
        eligible_forms=("title",),
        direct_target_earlier=direct_earlier,
        first_correct_rank=rank,
        direct_target_rank=direct_rank,
        top10=top10,
        config_hash="x",
    )


def test_wins_losses_are_defined_by_hit_at_5() -> None:
    dense = {"r": (_out("r", 1, 1), _out("r", 2, 8), _out("r", 3, None), _out("r", 4, 5))}
    bm25 = {"r": (_out("r", 1, 8), _out("r", 2, 2), _out("r", 3, None), _out("r", 4, 5))}
    result = r6_evaluate._wins_losses(dense, bm25)
    assert result["wins"] == {"count": 1, "issues": [{"repository": "r", "number": 1}]}
    assert result["losses"] == {"count": 1, "issues": [{"repository": "r", "number": 2}]}
    assert result["ties"] == 2


def test_length_summary_bins_and_percentiles() -> None:
    result = r6_evaluate._length_summary([1, 512, 513, 2048, 2049, 4096])
    assert result["n"] == 6
    assert result["le_512"] == 2
    assert result["513_2048"] == 2
    assert result["gt_2048"] == 2
    assert result["max"] == 4096
    assert result["p50"] == 1280.5


def test_missing_dataset_hash_refuses_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_path = tmp_path / "dataset.json"
    r6_dataset.write_frozen_dataset(r6_dataset.load_dataset(DEV), dataset_path)
    r6_dataset.dataset_hash_path(dataset_path).unlink()
    with pytest.raises(r6_dataset.R6DatasetError, match="hash record"):
        r6_evaluate.main(["--dataset", str(dataset_path), "--output-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out" / "results.json").exists()
    assert not (tmp_path / "out" / "per-query.jsonl").exists()
    assert capsys.readouterr().out == ""


def test_stopped_evaluation_writes_no_readable_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_path = tmp_path / "dataset.json"
    r6_dataset.write_frozen_dataset(r6_dataset.load_dataset(DEV), dataset_path)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("stopped halfway")

    monkeypatch.setattr(r6_evaluate, "build_results", fail)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="stopped halfway"):
        r6_evaluate.main(
            [
                "--dataset",
                str(dataset_path),
                "--output-dir",
                str(out),
                "--index-root",
                str(tmp_path),
            ]
        )
    assert not (out / "results.json").exists()
    assert not (out / "per-query.jsonl").exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("changed", [True, False])
def test_only_a_matching_fingerprint_reaches_the_ranking(
    changed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stored state is the unchanged dataset; no database is contacted."""

    stored = dict(r6_dataset.load_dataset(DEV).repositories)
    monkeypatch.setattr(dataset_module, "fingerprint_all", lambda _engine: stored)
    payload = json.loads(DEV.read_text())
    first_repo = sorted(payload["repositories"])[0]
    if changed:
        payload["repositories"][first_repo]["fingerprint"] = "0" * 64
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    dataset_path.with_name(dataset_path.name + ".sha256").write_text(
        hashlib.sha256(dataset_path.read_bytes()).hexdigest() + "  dataset.json\n"
    )

    def next_step(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the step after the check")

    monkeypatch.setattr(r6_evaluate, "load_corpus", next_step)
    expected = f"fingerprint mismatch: {first_repo}" if changed else "the step after the check"
    with pytest.raises(Exception, match=expected):
        r6_evaluate.main(["--dataset", str(dataset_path), "--output-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out" / "results.json").exists()


def test_successful_output_prints_paths_and_decider_check_not_raw_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_path = tmp_path / "dataset.json"
    r6_dataset.write_frozen_dataset(r6_dataset.load_dataset(DEV), dataset_path)
    tiny_results: dict[str, object] = {
        "primary": {},
        "repositories": ["astral-sh/uv", "astral-sh/ruff"],
    }
    monkeypatch.setattr(r6_evaluate, "build_results", lambda *args, **kwargs: (tiny_results, []))
    assert (
        r6_evaluate.main(["--dataset", str(dataset_path), "--output-dir", str(tmp_path / "out")])
        == 0
    )
    text = capsys.readouterr().out
    assert str(tmp_path / "out" / "results.json") in text
    assert str(tmp_path / "out" / "per-query.jsonl") in text
    assert "NO DECISION" in text
    assert '"primary"' not in text
    assert '"point"' not in text


def test_confirmatory_secondary_requires_primary_gate() -> None:
    assert r6_evaluate._confirmatory_flags([0.01, 0.2], [0.02, 0.3]) == (True, True)
    assert r6_evaluate._confirmatory_flags([-0.01, 0.2], [0.02, 0.3]) == (False, False)
    assert r6_evaluate._confirmatory_flags([0.01, 0.2], [-0.01, 0.3]) == (True, False)


def test_metric_panel_without_observations_is_unavailable_not_zero() -> None:
    summary = r6_evaluate._summary({"repo": ()})
    assert summary["pooled"]["status"] == "unavailable"
    assert summary["pooled"]["n"] == 0
    assert summary["pooled"]["reason"]
    assert summary["average"]["status"] == "unavailable"
