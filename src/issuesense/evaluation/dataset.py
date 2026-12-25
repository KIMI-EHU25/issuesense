"""Build and load the number-only development dataset for the BM25 evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.errors import IssueSenseError
from issuesense.evaluation.fingerprint import FINGERPRINT_VERSION, fingerprint_all
from issuesense.models import DuplicateLink, Issue, IssueTextVersion, Repository

QUERY_FORMS = ("title", "title_body")


@dataclass(frozen=True)
class DatasetQuery:
    repository: str
    number: int
    cluster_id: int
    earlier_cluster_members: tuple[int, ...]
    direct_target: int
    direct_target_earlier: bool
    eligible_forms: tuple[str, ...]

    @property
    def key(self) -> tuple[str, int]:
        return self.repository, self.number


@dataclass(frozen=True)
class DatasetRepository:
    slug: str
    fingerprint: str
    extracted_at: str
    issue_count: int
    version_count: int
    link_count: int
    link_accounting: dict[str, int]
    query_count: int
    acquisition_started_at: str | None = None
    acquisition_completed_at: str | None = None


@dataclass(frozen=True)
class EvaluationDataset:
    name: str
    extracted_at: str
    fingerprint_version: str
    repositories: dict[str, DatasetRepository]
    queries: tuple[DatasetQuery, ...]
    excluded_sources: tuple[dict[str, object], ...]
    reference_confirmations: tuple[dict[str, object], ...] = ()
    acquisition_windows: dict[str, dict[str, str]] = dataclass_field(default_factory=dict)


def build_dataset(
    engine: Engine,
    *,
    name: str = "dev-v1",
    extracted_at: datetime | None = None,
) -> EvaluationDataset:
    """Extract numbers-only queries and answer keys from a frozen database."""

    extraction_time = (extracted_at or datetime.now(UTC)).astimezone(UTC).isoformat()
    fingerprints = fingerprint_all(engine)
    with Session(engine) as session:
        repositories = list(
            session.scalars(select(Repository).order_by(Repository.owner, Repository.name)).all()
        )
        issue_rows = session.execute(
            select(
                Issue.id,
                Issue.repository_id,
                Issue.number,
                Issue.node_id,
                Issue.created_at,
            )
        ).all()
        by_node = {
            str(node_id): (int(repo_id), int(number), created_at)
            for _issue_id, repo_id, number, node_id, created_at in issue_rows
        }

        all_queries: list[DatasetQuery] = []
        all_excluded: list[dict[str, object]] = []
        repo_entries: dict[str, DatasetRepository] = {}
        for repository in repositories:
            slug = f"{repository.owner}/{repository.name}"
            repo_issue_rows = [row for row in issue_rows if row.repository_id == repository.id]
            by_number = {int(row.number): row for row in repo_issue_rows}
            by_id = {int(row.id): row for row in repo_issue_rows}

            version_metadata = session.execute(
                select(
                    IssueTextVersion.issue_id,
                    IssueTextVersion.field,
                    IssueTextVersion.valid_from,
                    IssueTextVersion.sequence,
                    IssueTextVersion.is_gap,
                )
                .join(Issue, Issue.id == IssueTextVersion.issue_id)
                .where(Issue.repository_id == repository.id)
            ).all()
            earliest: dict[tuple[int, str], tuple[datetime, int, bool]] = {}
            for issue_id, field, valid_from, sequence, is_gap in version_metadata:
                key = (int(issue_id), str(field))
                candidate = (valid_from, int(sequence), bool(is_gap))
                if key not in earliest or candidate[:2] < earliest[key][:2]:
                    earliest[key] = candidate

            link_rows = session.execute(
                select(DuplicateLink, Issue.number)
                .join(Issue, Issue.id == DuplicateLink.duplicate_issue_id)
                .where(Issue.repository_id == repository.id)
            ).all()
            accounting: defaultdict[str, int] = defaultdict(int)
            source_to_target: dict[int, int] = {}
            edges: list[tuple[int, int]] = []
            for link, _source_number in link_rows:
                accounting["all_links"] += 1
                if not link.is_current:
                    accounting["not_current"] += 1
                    continue
                accounting["current_links"] += 1
                if link.target_kind == "missing":
                    accounting["current_target_missing"] += 1
                    continue
                if link.target_kind != "issue":
                    accounting["current_non_issue_target"] += 1
                    continue
                if link.canonical_repository != slug:
                    accounting["current_other_repository"] += 1
                    continue
                target = by_node.get(link.canonical_node_id or "")
                if target is None:
                    accounting["current_target_not_stored"] += 1
                    continue
                target_repo_id, target_number, _target_created_at = target
                if target_repo_id != repository.id or target_number != link.canonical_number:
                    accounting["current_target_mismatch"] += 1
                    continue
                accounting["used_edges"] += 1
                source_id = int(link.duplicate_issue_id)
                source_to_target[source_id] = target_number
                edges.append((source_id, target_number))

            parent = {int(row.id): int(row.id) for row in repo_issue_rows}

            for source_id, target_number in edges:
                target_id = int(by_number[target_number].id)
                source_root = _find_root(parent, source_id)
                target_root = _find_root(parent, target_id)
                if source_root != target_root:
                    parent[target_root] = source_root

            components: defaultdict[int, list[int]] = defaultdict(list)
            for issue_id in parent:
                components[_find_root(parent, issue_id)].append(issue_id)

            pending_queries: list[tuple[DatasetQuery, int]] = []
            repo_excluded: list[dict[str, object]] = []
            cluster_sources: list[tuple[int, list[int]]] = []
            for source_id, direct_target in source_to_target.items():
                compact = by_id[source_id]
                source_number = int(compact.number)
                source_created = compact.created_at
                members = components[_find_root(parent, source_id)]
                earlier_members = sorted(
                    int(by_id[member].number)
                    for member in members
                    if by_id[member].created_at < source_created
                )
                if not earlier_members:
                    repo_excluded.append(
                        {
                            "repository": slug,
                            "number": source_number,
                            "reason": "no_earlier_cluster_member",
                        }
                    )
                    continue
                title_state = earliest.get((source_id, "title"))
                body_state = earliest.get((source_id, "body"))
                forms: list[str] = []
                if title_state is not None and not title_state[2]:
                    forms.append("title")
                if title_state is not None and body_state is not None and not body_state[2]:
                    forms.append("title_body")
                if not forms:
                    repo_excluded.append(
                        {
                            "repository": slug,
                            "number": source_number,
                            "reason": "no_eligible_query_form",
                        }
                    )
                    continue
                direct_number = int(direct_target)
                target_created = by_number[direct_number].created_at
                pending_queries.append(
                    (
                        DatasetQuery(
                            repository=slug,
                            number=source_number,
                            cluster_id=0,
                            earlier_cluster_members=tuple(earlier_members),
                            direct_target=direct_number,
                            direct_target_earlier=target_created < source_created,
                            eligible_forms=tuple(forms),
                        ),
                        _find_root(parent, source_id),
                    )
                )
                cluster_sources.append((_find_root(parent, source_id), sorted(members)))

            clusters = {root: members for root, members in cluster_sources}
            cluster_ids: dict[int, int] = {}
            for root in sorted(
                clusters, key=lambda item: min(by_id[m].number for m in clusters[item])
            ):
                cluster_ids[root] = len(cluster_ids) + 1
            repo_queries = [
                replace(query, cluster_id=cluster_ids[root]) for query, root in pending_queries
            ]
            repo_queries.sort(key=lambda query: query.number)
            all_queries.extend(repo_queries)
            all_excluded.extend(repo_excluded)
            repo_fingerprint = fingerprints[slug]
            repo_entries[slug] = DatasetRepository(
                slug=slug,
                fingerprint=repo_fingerprint.fingerprint,
                extracted_at=extraction_time,
                issue_count=repo_fingerprint.issue_count,
                version_count=repo_fingerprint.version_count,
                link_count=repo_fingerprint.link_count,
                link_accounting=dict(sorted(accounting.items())),
                query_count=len(repo_queries),
            )

    all_queries.sort(key=lambda query: (query.repository, query.number))
    all_excluded.sort(key=lambda item: (str(item["repository"]), int(str(item["number"]))))
    return EvaluationDataset(
        name=name,
        extracted_at=extraction_time,
        fingerprint_version=FINGERPRINT_VERSION,
        repositories=repo_entries,
        queries=tuple(all_queries),
        excluded_sources=tuple(all_excluded),
    )


def _find_root(parent: dict[int, int], value: int) -> int:
    while parent[value] != value:
        parent[value] = parent[parent[value]]
        value = parent[value]
    return value


def dataset_to_json(dataset: EvaluationDataset) -> dict[str, Any]:
    return {
        "schema": "issuesense-evaluation-dataset-v1",
        "name": dataset.name,
        "extracted_at": dataset.extracted_at,
        "fingerprint_version": dataset.fingerprint_version,
        "repositories": {
            slug: {
                "fingerprint": repo.fingerprint,
                "extracted_at": repo.extracted_at,
                "issue_count": repo.issue_count,
                "version_count": repo.version_count,
                "link_count": repo.link_count,
                "link_accounting": repo.link_accounting,
                "query_count": repo.query_count,
                **(
                    {"acquisition_started_at": repo.acquisition_started_at}
                    if repo.acquisition_started_at is not None
                    else {}
                ),
                **(
                    {"acquisition_completed_at": repo.acquisition_completed_at}
                    if repo.acquisition_completed_at is not None
                    else {}
                ),
            }
            for slug, repo in dataset.repositories.items()
        },
        "queries": [
            {
                "repository": query.repository,
                "number": query.number,
                "cluster_id": query.cluster_id,
                "earlier_cluster_members": list(query.earlier_cluster_members),
                "direct_target": query.direct_target,
                "direct_target_earlier": query.direct_target_earlier,
                "eligible_forms": list(query.eligible_forms),
            }
            for query in dataset.queries
        ],
        "excluded_sources": list(dataset.excluded_sources),
        **(
            {"reference_confirmations": list(dataset.reference_confirmations)}
            if dataset.reference_confirmations
            else {}
        ),
        **(
            {"acquisition_windows": dataset.acquisition_windows}
            if dataset.acquisition_windows
            else {}
        ),
    }


def write_dataset(dataset: EvaluationDataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset_to_json(dataset), indent=2, sort_keys=True) + "\n")


def load_dataset(path: Path) -> EvaluationDataset:
    raw: Any = json.loads(path.read_text())
    if raw.get("schema") != "issuesense-evaluation-dataset-v1":
        raise ValueError("unsupported evaluation dataset schema")
    repo_values: list[tuple[str, dict[str, Any]]] = list(raw["repositories"].items())
    repositories = {
        str(slug): DatasetRepository(
            slug=str(slug),
            fingerprint=str(value["fingerprint"]),
            extracted_at=str(value["extracted_at"]),
            issue_count=int(value["issue_count"]),
            version_count=int(value["version_count"]),
            link_count=int(value["link_count"]),
            link_accounting={str(k): int(v) for k, v in value["link_accounting"].items()},
            query_count=int(value["query_count"]),
            acquisition_started_at=(
                str(value["acquisition_started_at"]) if "acquisition_started_at" in value else None
            ),
            acquisition_completed_at=(
                str(value["acquisition_completed_at"])
                if "acquisition_completed_at" in value
                else None
            ),
        )
        for slug, value in repo_values
    }
    queries = tuple(
        DatasetQuery(
            repository=str(item["repository"]),
            number=int(item["number"]),
            cluster_id=int(item["cluster_id"]),
            earlier_cluster_members=tuple(
                int(number) for number in item["earlier_cluster_members"]
            ),
            direct_target=int(item["direct_target"]),
            direct_target_earlier=bool(item["direct_target_earlier"]),
            eligible_forms=tuple(str(form) for form in item["eligible_forms"]),
        )
        for item in raw["queries"]
    )
    return EvaluationDataset(
        name=str(raw["name"]),
        extracted_at=str(raw["extracted_at"]),
        fingerprint_version=str(raw["fingerprint_version"]),
        repositories=repositories,
        queries=queries,
        excluded_sources=tuple(dict(item) for item in raw.get("excluded_sources", [])),
        reference_confirmations=tuple(
            dict(item) for item in raw.get("reference_confirmations", [])
        ),
        acquisition_windows={
            str(slug): {str(k): str(v) for k, v in values.items()}
            for slug, values in raw.get("acquisition_windows", {}).items()
        },
    )


def ensure_dataset_fingerprints(engine: Engine, dataset: EvaluationDataset) -> None:
    """Refuse to evaluate when a repository fingerprint no longer matches."""

    if dataset.fingerprint_version != FINGERPRINT_VERSION:
        raise IssueSenseError("Evaluation dataset fingerprint version is not supported")
    current = fingerprint_all(engine)
    for slug, expected in dataset.repositories.items():
        actual = current.get(slug)
        if actual is None:
            raise IssueSenseError(f"Evaluation dataset repository is missing: {slug}")
        if actual.fingerprint != expected.fingerprint:
            raise IssueSenseError(f"Evaluation dataset fingerprint mismatch: {slug}")
        expected_counts = (
            expected.issue_count,
            expected.version_count,
            expected.link_count,
        )
        actual_counts = (actual.issue_count, actual.version_count, actual.link_count)
        if expected_counts != actual_counts:
            raise IssueSenseError(f"Evaluation dataset count mismatch: {slug}")
