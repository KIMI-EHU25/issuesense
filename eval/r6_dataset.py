"""Build the numbers-only R6 dataset for any selected repositories."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from r6_db import require_r6_database
from r6_freeze import guard_for_dataset
from r6_guard import R6FreezeError
from sqlalchemy import select
from sqlalchemy.orm import Session

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.evaluation.dataset import (
    EvaluationDataset,
    build_dataset,
    dataset_to_json,
    load_dataset,
)
from issuesense.models import Repository, SyncRun


class R6DatasetError(R6FreezeError):
    """The R6 dataset/hash record is missing or not frozen."""


def select_repositories(
    dataset: EvaluationDataset, repositories: Sequence[str]
) -> EvaluationDataset:
    """Keep exactly the requested repositories from a built dataset."""

    requested = list(dict.fromkeys(repositories))
    if not requested:
        raise ValueError("at least one repository is required")
    unknown = sorted(set(requested) - set(dataset.repositories))
    if unknown:
        raise ValueError("repository is not in the database: " + ", ".join(unknown))
    keep = set(requested)
    return EvaluationDataset(
        name=dataset.name,
        extracted_at=dataset.extracted_at,
        fingerprint_version=dataset.fingerprint_version,
        repositories={key: value for key, value in dataset.repositories.items() if key in keep},
        queries=tuple(query for query in dataset.queries if query.repository in keep),
        excluded_sources=tuple(
            item for item in dataset.excluded_sources if str(item["repository"]) in keep
        ),
        reference_confirmations=dataset.reference_confirmations,
        acquisition_windows=dataset.acquisition_windows,
    )


def acquisition_windows(engine: Any, repositories: Sequence[str]) -> dict[str, dict[str, str]]:
    """Latest completed full sync interval for each repository."""

    result: dict[str, dict[str, str]] = {}
    with Session(engine) as session:
        for slug in repositories:
            owner, _, name = slug.partition("/")
            repository = session.scalar(
                select(Repository).where(Repository.owner == owner, Repository.name == name)
            )
            if repository is None:
                continue
            run = session.scalars(
                select(SyncRun)
                .where(
                    SyncRun.repository_id == repository.id,
                    SyncRun.mode == "full",
                    SyncRun.status == "completed",
                    SyncRun.finished_at.is_not(None),
                )
                .order_by(SyncRun.finished_at.desc(), SyncRun.id.desc())
            ).first()
            if run is not None and run.finished_at is not None:
                result[slug] = {
                    "started_at": run.started_at.astimezone(UTC).isoformat(),
                    "completed_at": run.finished_at.astimezone(UTC).isoformat(),
                }
    return result


def build_r6_dataset(
    engine: Any,
    repositories: Sequence[str],
    *,
    name: str = "r6-rehearsal",
    extracted_at: datetime | None = None,
    reference_confirmations: Sequence[Mapping[str, object]] = (),
) -> EvaluationDataset:
    """Build from the current database, then select only the named repositories."""

    full = build_dataset(engine, name=name, extracted_at=extracted_at)
    selected = select_repositories(full, repositories)
    windows = acquisition_windows(engine, repositories)
    repo_values = {
        slug: replace(
            value,
            acquisition_started_at=windows.get(slug, {}).get("started_at"),
            acquisition_completed_at=windows.get(slug, {}).get("completed_at"),
        )
        for slug, value in selected.repositories.items()
    }
    return replace(
        selected,
        repositories=repo_values,
        reference_confirmations=tuple(dict(item) for item in reference_confirmations),
        acquisition_windows=windows,
    )


def dataset_hash_path(dataset_path: Path) -> Path:
    return dataset_path.with_name(dataset_path.name + ".sha256")


def dataset_bytes(dataset: EvaluationDataset) -> bytes:
    return (json.dumps(dataset_to_json(dataset), indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_frozen_dataset(dataset: EvaluationDataset, output: Path) -> str:
    """Write the dataset and its separate hash record; return the hash."""

    payload = dataset_bytes(dataset)
    digest = hashlib.sha256(payload).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    dataset_hash_path(output).write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    return digest


def load_frozen_dataset(
    dataset_path: Path, *, hash_record: Path | None = None
) -> EvaluationDataset:
    """Refuse to load unless the separately recorded dataset SHA-256 matches."""

    record = hash_record if hash_record is not None else dataset_hash_path(dataset_path)
    if not record.is_file():
        raise R6DatasetError("the R6 dataset hash record is missing; refusing to evaluate")
    try:
        fields = record.read_text(encoding="utf-8").strip().split()
    except OSError as exc:
        raise R6DatasetError("the R6 dataset hash record is unreadable") from exc
    if not fields:
        raise R6DatasetError("the R6 dataset hash record is empty")
    actual = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if fields[0] != actual:
        raise R6DatasetError("the R6 dataset hash does not match its recorded freeze hash")
    return load_dataset(dataset_path)


def exclusion_summary(dataset: EvaluationDataset) -> dict[str, Any]:
    links: defaultdict[str, int] = defaultdict(int)
    for repository in dataset.repositories.values():
        for key, value in repository.link_accounting.items():
            links[key] += int(value)
    excluded = Counter(str(item.get("reason")) for item in dataset.excluded_sources)
    return {
        "link_accounting": dict(sorted(links.items())),
        "excluded_sources_by_reason": dict(sorted(excluded.items())),
        "excluded_sources_total": len(dataset.excluded_sources),
        "excluded_sources": list(dataset.excluded_sources),
    }


def dataset_summary(dataset: EvaluationDataset) -> dict[str, Any]:
    clusters = {(query.repository, query.cluster_id) for query in dataset.queries}
    counts = Counter(query.repository for query in dataset.queries)
    return {
        "name": dataset.name,
        "corpus_time": dataset.extracted_at,
        "fingerprint_version": dataset.fingerprint_version,
        "repositories": {
            slug: {
                "fingerprint": repository.fingerprint,
                "issue_count": repository.issue_count,
                "version_count": repository.version_count,
                "link_count": repository.link_count,
                "query_count": repository.query_count,
            }
            for slug, repository in dataset.repositories.items()
        },
        "queries": len(dataset.queries),
        "queries_by_repository": dict(sorted(counts.items())),
        "acquisition_windows": dataset.acquisition_windows,
        "reference_confirmations": len(dataset.reference_confirmations),
        "clusters": len(clusters),
        "clusters_by_repository": {
            repository: len({c for r, c in clusters if r == repository})
            for repository in sorted(dataset.repositories)
        },
        **exclusion_summary(dataset),
    }


def _corpus_time(value: str | None) -> datetime | None:
    if value is None:
        return None
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("--corpus-time must include a timezone")
    return parsed.astimezone(UTC)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", nargs="+", required=True)
    parser.add_argument("--name", default="r6-rehearsal")
    parser.add_argument("--corpus-time", help="ISO UTC; defaults to now")
    parser.add_argument("--output", type=Path, default=Path("runs/r6/dataset.json"))
    parser.add_argument("--protocol-freeze", type=Path)
    parser.add_argument("--reference-confirmations", type=Path)
    args = parser.parse_args(argv)
    guard_for_dataset(args.repositories, args.protocol_freeze)
    require_r6_database(args.repositories)
    confirmations: Sequence[Mapping[str, object]] = ()
    if args.reference_confirmations is not None:
        payload = json.loads(args.reference_confirmations.read_text())
        if payload.get("schema") != "issuesense-r6-reference-confirmations-v1":
            raise ValueError("unsupported reference confirmation schema")
        from r6_reference_check import validate_confirmations

        confirmations = tuple(validate_confirmations(payload))
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    try:
        dataset = build_r6_dataset(
            engine,
            args.repositories,
            name=args.name,
            extracted_at=_corpus_time(args.corpus_time),
            reference_confirmations=confirmations,
        )
    finally:
        engine.dispose()
    digest = write_frozen_dataset(dataset, args.output)
    summary = dataset_summary(dataset)
    print(json.dumps({"dataset_sha256": digest, **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    from issuesense.safe_output import run_safely

    raise SystemExit(run_safely(main))
