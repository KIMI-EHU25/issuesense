from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_dataset  # type: ignore[import-not-found]  # noqa: E402
import r6_freeze  # type: ignore[import-not-found]  # noqa: E402

from issuesense.evaluation.dataset import load_dataset  # noqa: E402

DEV = ROOT / "eval" / "datasets" / "dev-v1.json"

GIT_AVAILABLE = (ROOT / ".git").exists() and subprocess.run(
    ["git", "-C", str(ROOT), "rev-parse", "--git-dir"], capture_output=True
).returncode == 0
pytestmark = pytest.mark.skipif(
    not GIT_AVAILABLE, reason="freeze records can only be checked inside a Git checkout"
)


def _head() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def _protocol() -> dict[str, object]:
    return {
        "schema": "issuesense-r6-protocol-freeze-v1",
        "created_at": "2026-12-25T12:00:00+00:00",
        "protocol_sha256": r6_freeze.protocol_sha256(),
        "code_commit": _head(),
        "settings_sha256": r6_freeze._sha(r6_freeze.SETTINGS_PATH),
        "model_manifest_sha256": r6_freeze._sha(r6_freeze.MODEL_MANIFEST_PATH),
        "python": "3.12.13",
        "libraries": {
            "numpy": "2.5.5",
            "safetensors": "0.8.0",
            "torch": "2.16.0",
            "transformers": "5.27.1",
        },
        "rehearsal": {
            "history_rule": "r6",
            "dataset_sha256": "a" * 64,
            "results_sha256": "b" * 64,
            "per_query_sha256": "c" * 64,
        },
        "approval": {"manager": "test", "advisor": "test", "date": "2026-12-25"},
    }


def _write(path: Path, record: dict[str, object]) -> Path:
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def _dataset(tmp_path: Path) -> tuple[Path, Path]:
    dataset = load_dataset(DEV)
    repos = {
        slug: replace(
            repo,
            acquisition_started_at="2026-12-23T16:00:00+00:00",
            acquisition_completed_at="2026-12-23T16:30:00+00:00",
        )
        for slug, repo in dataset.repositories.items()
    }
    dataset = replace(dataset, repositories=repos)
    path = tmp_path / "dataset.json"
    r6_dataset.write_frozen_dataset(dataset, path)
    protocol = _write(tmp_path / "r6-protocol-freeze.json", _protocol())
    freeze = tmp_path / "r6-dataset-freeze.json"
    _write(freeze, r6_freeze.dataset_freeze_payload(path, protocol))
    return path, freeze


def test_no_protocol_freeze_refuses_final_repository(tmp_path: Path) -> None:
    assert r6_freeze.guard_for_dataset(["astral-sh/uv", "astral-sh/ruff"]) is None
    with pytest.raises(r6_freeze.R6FreezeError, match="missing"):
        r6_freeze.guard_for_dataset(["microsoft/playwright"], tmp_path / "missing.json")


def test_valid_protocol_freeze_and_its_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path / "protocol.json", _protocol())
    record = r6_freeze.validate_protocol_freeze(path, check_models=False, check_versions=False)
    assert record["schema"] == "issuesense-r6-protocol-freeze-v1"
    monkeypatch.setattr(r6_freeze, "_check_models", lambda: None)
    monkeypatch.setattr(
        r6_freeze,
        "current_environment",
        lambda: {
            "python": "3.12.13",
            "libraries": {
                "numpy": "2.5.5",
                "safetensors": "0.8.0",
                "torch": "2.16.0",
                "transformers": "5.27.1",
            },
        },
    )
    assert r6_freeze.guard_for_dataset(["vitejs/vite"], path) == record


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("protocol_sha256", "0" * 64),
        ("settings_sha256", "0" * 64),
        ("model_manifest_sha256", "0" * 64),
        ("code_commit", "0" * 40),
    ],
)
def test_changed_protocol_settings_model_or_code_is_refused(
    tmp_path: Path, where: str, value: str
) -> None:
    payload = _protocol()
    payload[where] = value
    path = _write(tmp_path / "protocol.json", payload)
    with pytest.raises(r6_freeze.R6FreezeError):
        r6_freeze.validate_protocol_freeze(path, check_models=False, check_versions=False)


def test_changed_code_is_refused(tmp_path: Path) -> None:
    payload = _protocol()
    payload["code_commit"] = "4fc32b9" + "0" * 33
    path = _write(tmp_path / "protocol.json", payload)
    with pytest.raises(r6_freeze.R6FreezeError):
        r6_freeze.validate_protocol_freeze(path, check_models=False, check_versions=False)


def test_dataset_freeze_valid_and_changed_data_refused(tmp_path: Path) -> None:
    dataset, freeze = _dataset(tmp_path)
    protocol = tmp_path / "r6-protocol-freeze.json"
    record = r6_freeze.validate_dataset_freeze(
        dataset, freeze, protocol, require_final=False, check_models=False, check_versions=False
    )
    assert record["schema"] == "issuesense-r6-dataset-freeze-v1"
    dataset.write_bytes(dataset.read_bytes() + b"\n")
    with pytest.raises(r6_freeze.R6FreezeError, match="dataset bytes"):
        r6_freeze.validate_dataset_freeze(
            dataset, freeze, protocol, require_final=False, check_models=False, check_versions=False
        )


def test_freezes_that_do_not_belong_together_are_refused(tmp_path: Path) -> None:
    dataset, freeze = _dataset(tmp_path)
    other_payload = _protocol()
    other_payload["created_at"] = "2026-12-25T13:00:00+00:00"
    other = _write(tmp_path / "other-protocol.json", other_payload)
    with pytest.raises(r6_freeze.R6FreezeError, match="protocol-freeze file"):
        r6_freeze.validate_dataset_freeze(
            dataset, freeze, other, require_final=False, check_models=False, check_versions=False
        )


def test_dataset_freeze_fingerprint_mismatch_is_refused(tmp_path: Path) -> None:
    dataset, freeze = _dataset(tmp_path)
    protocol = tmp_path / "r6-protocol-freeze.json"
    payload = json.loads(freeze.read_text())
    payload["repositories"]["astral-sh/uv"]["fingerprint"] = "0" * 64
    freeze.write_text(json.dumps(payload))
    with pytest.raises(r6_freeze.R6FreezeError, match="repositories"):
        r6_freeze.validate_dataset_freeze(
            dataset, freeze, protocol, require_final=False, check_models=False, check_versions=False
        )


def test_changed_environment_versions_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _protocol()
    path = _write(tmp_path / "protocol.json", payload)
    monkeypatch.setattr(
        r6_freeze,
        "current_environment",
        lambda: {
            "python": "3.12.13",
            "libraries": {
                "numpy": "0.0.0",
                "safetensors": "0.8.0",
                "torch": "2.16.0",
                "transformers": "5.27.1",
            },
        },
    )
    with pytest.raises(r6_freeze.R6FreezeError, match="versions"):
        r6_freeze.validate_protocol_freeze(path, check_models=False)


@pytest.mark.parametrize("relative", ["eval/r2b_long_error.py", "uv.lock", "pyproject.toml"])
def test_changed_tracked_code_outside_previous_scope_is_refused(
    tmp_path: Path, relative: str
) -> None:
    path = _write(tmp_path / "protocol.json", _protocol())
    target = ROOT / relative
    original = target.read_bytes()
    try:
        target.write_bytes(original + b"\n# r6 mutation probe\n")
        with pytest.raises(r6_freeze.R6FreezeError, match="differ"):
            r6_freeze.validate_protocol_freeze(path, check_models=False, check_versions=False)
    finally:
        target.write_bytes(original)


@pytest.mark.parametrize("relative", ["src/r6_untracked_probe.py", "eval/numpy.py"])
def test_untracked_code_in_scope_is_refused(tmp_path: Path, relative: str) -> None:
    path = _write(tmp_path / "protocol.json", _protocol())
    target = ROOT / relative
    assert not target.exists()
    try:
        target.write_text("# untracked probe\n")
        with pytest.raises(r6_freeze.R6FreezeError, match="differ"):
            r6_freeze.validate_protocol_freeze(path, check_models=False, check_versions=False)
    finally:
        target.unlink(missing_ok=True)
