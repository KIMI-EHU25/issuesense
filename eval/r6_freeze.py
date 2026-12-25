"""Exact R6 freeze records and their checker.

Two files, both created outside the worker tools and never by this module:

* ``eval/r6-protocol-freeze.json`` (schema ``issuesense-r6-protocol-freeze-v1``)

  {
    "schema": "issuesense-r6-protocol-freeze-v1",
    "created_at": "2026-12-25T...Z",
    "protocol_sha256": "<64 hex>",
    "code_commit": "<40 lower-case hex commit, ancestor of HEAD>",
    "settings_sha256": "<sha256 of eval/final-settings-r2b.json>",
    "model_manifest_sha256": "<sha256 of eval/r2b-models.json>",
    "python": "3.12.13",
    "libraries": {"numpy": "2.5.5", "safetensors": "0.8.0",
                  "torch": "2.16.0", "transformers": "5.27.1"},
    "rehearsal": {
      "history_rule": "r6",
      "dataset_sha256": "...", "results_sha256": "...", "per_query_sha256": "..."
    },
    "approval": {"manager": "...", "advisor": "...", "date": "2026-12-25"}
  }

* ``eval/r6-dataset-freeze.json`` (schema ``issuesense-r6-dataset-freeze-v1``)

  {
    "schema": "issuesense-r6-dataset-freeze-v1",
    "created_at": "...",
    "protocol_freeze_sha256": "<sha256 of the protocol-freeze FILE>",
    "protocol_sha256": "<same as protocol freeze>",
    "code_commit": "<same as protocol freeze>",
    "settings_sha256": "<same as protocol freeze>",
    "model_manifest_sha256": "<same as protocol freeze>",
    "dataset_sha256": "<sha256 of the dataset FILE>",
    "dataset_name": "...", "extracted_at": "...", "fingerprint_version": "...",
    "repositories": {slug: {"fingerprint": "...", "acquisition_started_at": "...",
       "acquisition_completed_at": "...", "issue_count": N, "version_count": N,
       "link_count": N, "query_count": N}},
    "counts": {"queries": N, "clusters": N, "query_forms": {},
       "by_repository": {slug: {"queries": N, "clusters": N}}},
    "exclusions": {"link_accounting": {}, "excluded_sources_by_reason": {},
       "excluded_sources_total": N},
    "reference_confirmations": [...same list as the dataset...],
    "checks": {"dataset_hash": true, "fingerprints": true, "counts": true,
       "reference_confirmations": true}
  }

The values are the approval surface.  The checker recomputes all of them; the
``checks`` object is descriptive and cannot turn an invalid record valid.
The code check covers all of src/, eval/ (except the two freeze records),
migrations/, pyproject.toml, uv.lock and untracked files there.  The python
and libraries fields are compared with the installed interpreter/library
versions at validation time.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from r6_guard import FINAL_REPOSITORIES, R6FreezeError, protocol_sha256

from issuesense.embeddings.registry import MODEL_SPECS, get_models_dir, verify_model_files
from issuesense.evaluation.dataset import EvaluationDataset, load_dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL_FREEZE = ROOT / "eval" / "r6-protocol-freeze.json"
DEFAULT_DATASET_FREEZE = ROOT / "eval" / "r6-dataset-freeze.json"
SETTINGS_PATH = ROOT / "eval" / "final-settings-r2b.json"
MODEL_MANIFEST_PATH = ROOT / "eval" / "r2b-models.json"
HEX = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
CODE_SCAN_PATHS = ("src", "eval", "migrations", "pyproject.toml", "uv.lock")
FREEZE_FILES = {"eval/r6-protocol-freeze.json", "eval/r6-dataset-freeze.json"}
LIBRARIES = ("numpy", "safetensors", "torch", "transformers")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise R6FreezeError(f"the {label} is missing; refusing")
    try:
        value: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise R6FreezeError(f"the {label} is unreadable") from exc
    if not isinstance(value, dict):
        raise R6FreezeError(f"the {label} is invalid")
    return value


def _approval(record: Mapping[str, Any]) -> None:
    approval = record.get("approval")
    if not isinstance(approval, dict) or not all(
        isinstance(approval.get(key), str) and approval[key].strip()
        for key in ("manager", "advisor", "date")
    ):
        raise R6FreezeError("the R6 freeze record does not contain the approval")


def _code_matches(commit: str) -> None:
    if not COMMIT.fullmatch(commit):
        raise R6FreezeError("the R6 freeze record does not contain a 40-hex code commit")
    ancestor = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, "HEAD"],
        capture_output=True,
        text=True,
    )
    if ancestor.returncode != 0:
        raise R6FreezeError("the recorded code commit is not an ancestor of HEAD")
    diff = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-only", commit, "--", *CODE_SCAN_PATHS],
        capture_output=True,
        text=True,
    )
    if diff.returncode != 0:
        raise R6FreezeError("cannot check the recorded code commit")
    untracked = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            *CODE_SCAN_PATHS,
        ],
        capture_output=True,
        text=True,
    )
    if untracked.returncode != 0:
        raise R6FreezeError("cannot check untracked code files")
    changed = sorted(
        {item for item in diff.stdout.splitlines() if item}
        | {item for item in untracked.stdout.splitlines() if item}
    )
    changed = [item for item in changed if item not in FREEZE_FILES]
    if changed:
        raise R6FreezeError(
            "the code or frozen settings differ from the recorded commit: " + ", ".join(changed[:5])
        )


def current_environment() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "libraries": {name: importlib.metadata.version(name) for name in LIBRARIES},
    }


def _check_models() -> None:
    models = get_models_dir()
    for spec in MODEL_SPECS.values():
        verify_model_files(models, spec)


def validate_protocol_freeze(
    path: Path | str | None = None,
    *,
    check_models: bool = True,
    check_versions: bool = True,
) -> dict[str, Any]:
    record_path = Path(path) if path is not None else DEFAULT_PROTOCOL_FREEZE
    record = _record(record_path, "R6 protocol freeze")
    if record.get("schema") != "issuesense-r6-protocol-freeze-v1":
        raise R6FreezeError("the R6 protocol freeze schema is not approved")
    if record.get("protocol_sha256") != protocol_sha256():
        raise R6FreezeError("the R6 protocol freeze does not contain this protocol's SHA-256")
    if record.get("settings_sha256") != _sha(SETTINGS_PATH):
        raise R6FreezeError("the R6 protocol freeze settings SHA-256 does not match")
    if record.get("model_manifest_sha256") != _sha(MODEL_MANIFEST_PATH):
        raise R6FreezeError("the R6 protocol freeze model manifest SHA-256 does not match")
    if check_versions:
        try:
            current = current_environment()
        except importlib.metadata.PackageNotFoundError as exc:
            raise R6FreezeError("the installed library versions cannot be checked") from exc
        if record.get("python") != current.get("python") or record.get("libraries") != current.get(
            "libraries"
        ):
            raise R6FreezeError(
                "the protocol freeze Python or installed library versions do not match"
            )
    commit = record.get("code_commit")
    if not isinstance(commit, str):
        raise R6FreezeError("the R6 protocol freeze does not contain a code commit")
    _code_matches(commit)
    _approval(record)
    rehearsal = record.get("rehearsal")
    if not isinstance(rehearsal, dict) or rehearsal.get("history_rule") != "r6":
        raise R6FreezeError("the R6 protocol freeze has no successful new-history rehearsal")
    for key in ("dataset_sha256", "results_sha256", "per_query_sha256"):
        value = rehearsal.get(key)
        if not isinstance(value, str) or not HEX.fullmatch(value):
            raise R6FreezeError(f"the R6 protocol freeze rehearsal {key} is invalid")
    if check_models:
        _check_models()
    return record


def dataset_freeze_payload(dataset_path: Path, protocol_record_path: Path) -> dict[str, Any]:
    """The format helper for tests/rehearsal; the real file is the Manager's."""

    from r6_dataset import exclusion_summary

    dataset = load_dataset(dataset_path)
    protocol = _record(protocol_record_path, "R6 protocol freeze")
    excluded = exclusion_summary(dataset)
    forms = Counter(form for query in dataset.queries for form in query.eligible_forms)
    clusters = {(query.repository, query.cluster_id) for query in dataset.queries}
    payload: dict[str, Any] = {
        "schema": "issuesense-r6-dataset-freeze-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "protocol_freeze_sha256": _sha(protocol_record_path),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "code_commit": protocol.get("code_commit"),
        "settings_sha256": protocol.get("settings_sha256"),
        "model_manifest_sha256": protocol.get("model_manifest_sha256"),
        "dataset_sha256": _sha(dataset_path),
        "dataset_name": dataset.name,
        "extracted_at": dataset.extracted_at,
        "fingerprint_version": dataset.fingerprint_version,
        "repositories": {
            slug: {
                "fingerprint": repo.fingerprint,
                "acquisition_started_at": repo.acquisition_started_at,
                "acquisition_completed_at": repo.acquisition_completed_at,
                "issue_count": repo.issue_count,
                "version_count": repo.version_count,
                "link_count": repo.link_count,
                "query_count": repo.query_count,
            }
            for slug, repo in dataset.repositories.items()
        },
        "counts": {
            "queries": len(dataset.queries),
            "clusters": len(clusters),
            "query_forms": dict(sorted(forms.items())),
            "by_repository": {
                slug: {
                    "queries": sum(1 for q in dataset.queries if q.repository == slug),
                    "clusters": len({c for r, c in clusters if r == slug}),
                }
                for slug in sorted(dataset.repositories)
            },
        },
        "exclusions": excluded,
        "reference_confirmations": list(dataset.reference_confirmations),
        "checks": {
            "dataset_hash": True,
            "fingerprints": True,
            "counts": True,
            "reference_confirmations": True,
        },
    }
    return payload


def write_dataset_freeze(dataset_path: Path, protocol_record_path: Path, output: Path) -> Path:
    """Manageable helper for the Manager's dataset-freeze step (not run by tools)."""

    payload = dataset_freeze_payload(dataset_path, protocol_record_path)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return output


def _expected_freeze_from_dataset(dataset: EvaluationDataset) -> dict[str, Any]:
    from r6_dataset import exclusion_summary

    excluded = exclusion_summary(dataset)
    forms = Counter(form for query in dataset.queries for form in query.eligible_forms)
    clusters = {(query.repository, query.cluster_id) for query in dataset.queries}
    return {
        "dataset_name": dataset.name,
        "extracted_at": dataset.extracted_at,
        "fingerprint_version": dataset.fingerprint_version,
        "repositories": {
            slug: {
                "fingerprint": repo.fingerprint,
                "acquisition_started_at": repo.acquisition_started_at,
                "acquisition_completed_at": repo.acquisition_completed_at,
                "issue_count": repo.issue_count,
                "version_count": repo.version_count,
                "link_count": repo.link_count,
                "query_count": repo.query_count,
            }
            for slug, repo in dataset.repositories.items()
        },
        "counts": {
            "queries": len(dataset.queries),
            "clusters": len(clusters),
            "query_forms": dict(sorted(forms.items())),
            "by_repository": {
                slug: {
                    "queries": sum(1 for q in dataset.queries if q.repository == slug),
                    "clusters": len({c for r, c in clusters if r == slug}),
                }
                for slug in sorted(dataset.repositories)
            },
        },
        "exclusions": excluded,
        "reference_confirmations": list(dataset.reference_confirmations),
    }


def validate_dataset_freeze(
    dataset_path: Path,
    dataset_freeze_path: Path | str | None = None,
    protocol_freeze_path: Path | str | None = None,
    *,
    require_final: bool = True,
    check_models: bool = True,
    check_versions: bool = True,
) -> dict[str, Any]:
    protocol_path = (
        Path(protocol_freeze_path) if protocol_freeze_path is not None else DEFAULT_PROTOCOL_FREEZE
    )
    protocol = validate_protocol_freeze(
        protocol_path, check_models=check_models, check_versions=check_versions
    )
    path = Path(dataset_freeze_path) if dataset_freeze_path is not None else DEFAULT_DATASET_FREEZE
    record = _record(path, "R6 dataset freeze")
    if record.get("schema") != "issuesense-r6-dataset-freeze-v1":
        raise R6FreezeError("the R6 dataset freeze schema is not approved")
    for key in ("protocol_sha256", "code_commit", "settings_sha256", "model_manifest_sha256"):
        if record.get(key) != protocol.get(key):
            raise R6FreezeError(f"the R6 dataset freeze does not belong to this protocol ({key})")
    if record.get("protocol_freeze_sha256") != _sha(protocol_path):
        raise R6FreezeError("the R6 dataset freeze is not for this protocol-freeze file")
    if record.get("dataset_sha256") != _sha(dataset_path):
        raise R6FreezeError("the R6 dataset freeze does not match the dataset bytes")
    dataset = load_dataset(dataset_path)
    if require_final and set(dataset.repositories) != FINAL_REPOSITORIES:
        raise R6FreezeError("R6 scoring requires all three final repositories")
    expected = _expected_freeze_from_dataset(dataset)
    for key, value in expected.items():
        if record.get(key) != value:
            raise R6FreezeError(f"the R6 dataset freeze does not match the dataset ({key})")
    return record


def guard_for_dataset(
    repositories: Sequence[str],
    protocol_freeze_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """A final-repository dataset may be built only under a valid protocol freeze."""

    if not set(repositories) & FINAL_REPOSITORIES:
        if protocol_freeze_path is None:
            return None
        return validate_protocol_freeze(protocol_freeze_path)
    return validate_protocol_freeze(protocol_freeze_path)


def guard_for_scoring(
    dataset_path: Path,
    protocol_freeze_path: Path | str | None = None,
    dataset_freeze_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Final scoring needs both valid records, joined to each other and the bytes."""

    dataset = load_dataset(dataset_path)
    if not set(dataset.repositories) & FINAL_REPOSITORIES:
        if dataset_freeze_path is None:
            return None
        return validate_dataset_freeze(
            dataset_path,
            dataset_freeze_path,
            protocol_freeze_path,
            require_final=False,
        )
    return validate_dataset_freeze(
        dataset_path, dataset_freeze_path, protocol_freeze_path, require_final=True
    )
