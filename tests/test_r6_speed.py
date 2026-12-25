from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_speed  # type: ignore[import-not-found]  # noqa: E402

DEV = ROOT / "eval" / "datasets" / "dev-v1.json"


def _arguments(tmp_path: Path) -> list[str]:
    results = tmp_path / "results.json"
    results.write_text("{}")
    return [
        "--step",
        "measure",
        "--dataset",
        str(DEV),
        "--results",
        str(results),
        "--identity",
        str(tmp_path / "identity.json"),
        "--output",
        str(tmp_path / "speed.json"),
    ]


def test_measuring_needs_the_prepared_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(r6_speed, "require_r6_database", lambda repositories: "test")
    with pytest.raises(ValueError, match="run --step prepare"):
        r6_speed.main(_arguments(tmp_path))
    assert not (tmp_path / "speed.json").exists()


@pytest.mark.parametrize(
    "changed",
    [
        "dataset_sha256",
        "results_sha256",
        "protocol_freeze_sha256",
        "dataset_freeze_sha256",
        "speed_tool_sha256",
    ],
)
def test_measuring_refuses_an_input_that_changed_since_the_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    monkeypatch.setattr(r6_speed, "require_r6_database", lambda repositories: "test")
    arguments = _arguments(tmp_path)
    identity: dict[str, str | None] = {
        "dataset_sha256": r6_speed.hashlib.sha256(DEV.read_bytes()).hexdigest(),
        "results_sha256": r6_speed.hashlib.sha256(b"{}").hexdigest(),
        "protocol_freeze_sha256": None,
        "dataset_freeze_sha256": None,
        "speed_tool_sha256": r6_speed.hashlib.sha256(
            Path(r6_speed.__file__).read_bytes()
        ).hexdigest(),
    }
    identity[changed] = "0" * 64
    (tmp_path / "identity.json").write_text(json.dumps(identity))
    with pytest.raises(ValueError, match="an input changed"):
        r6_speed.main(arguments)
    assert not (tmp_path / "speed.json").exists()


def test_preparing_checks_the_freeze_records_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = _arguments(tmp_path)
    arguments[1] = "prepare"
    monkeypatch.setattr(r6_speed, "require_r6_database", lambda repositories: "test")

    def refuse(*args: object) -> None:
        raise PermissionError("freeze check reached")

    monkeypatch.setattr(r6_speed, "guard_for_scoring", refuse)
    with pytest.raises(PermissionError, match="freeze check reached"):
        r6_speed.main(arguments)
    assert not (tmp_path / "identity.json").exists()


@pytest.mark.parametrize(("system", "reported"), [("linux", 2_000_000), ("darwin", 2_048_000_000)])
def test_peak_memory_knows_the_unit_of_the_system(
    monkeypatch: pytest.MonkeyPatch, system: str, reported: int
) -> None:
    monkeypatch.setattr(r6_speed.sys, "platform", system)
    monkeypatch.setattr(
        r6_speed.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=reported)
    )
    assert r6_speed._peak_rss_gb() == 2.05
