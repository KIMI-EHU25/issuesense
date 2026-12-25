"""Build the numbers-only R6 dataset for any selected repositories."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from r6_guard import R6FreezeError, guard_repositories

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.evaluation.dataset import (
    EvaluationDataset,
    build_dataset,
    dataset_to_json,
    load_dataset,
)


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
    )


def build_r6_dataset(
    engine: Any,
    repositories: Sequence[str],
    *,
    name: str = "r6-rehearsal",
    extracted_at: datetime | None = None,
) -> EvaluationDataset:
    """Build from the current database, then select only the named repositories."""

    full = build_dataset(engine, name=name, extracted_at=extracted_at)
    return select_repositories(full, repositories)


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
    parser.add_argument("--freeze-record", type=Path)
    args = parser.parse_args(argv)
    guard_repositories(args.repositories, args.freeze_record)
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    try:
        dataset = build_r6_dataset(
            engine,
            args.repositories,
            name=args.name,
            extracted_at=_corpus_time(args.corpus_time),
        )
    finally:
        engine.dispose()
    digest = write_frozen_dataset(dataset, args.output)
    summary = dataset_summary(dataset)
    print(json.dumps({"dataset_sha256": digest, **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
