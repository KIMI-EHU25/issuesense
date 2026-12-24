from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import Stemmer  # type: ignore[import-not-found]
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from issuesense.errors import IssueSenseError
from issuesense.evaluation import runner as evaluation_runner
from issuesense.evaluation.bm25 import BM25Setting, all_settings
from issuesense.evaluation.bootstrap import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED
from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus, load_corpus
from issuesense.evaluation.dataset import (
    EvaluationDataset,
    build_dataset,
    ensure_dataset_fingerprints,
)
from issuesense.evaluation.fingerprint import fingerprint_all
from issuesense.evaluation.replay import ReplayState
from issuesense.evaluation.runner import run_evaluation
from issuesense.models import DuplicateLink, Issue, IssueTextVersion, Repository

T0 = datetime(2024, 1, 1, tzinfo=UTC)
WORDS = ("red", "blue", "green", "delta", "omega", "alpha", "beta", "gamma")
REPOSITORIES = ("org/alpha", "org/beta")
_STEMMER = Stemmer.Stemmer("english")


def _fixture_issue_specs(seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    specs: list[dict[str, object]] = []
    for number in range(1, 15):
        created = T0 + timedelta(hours=number - 1)
        title = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 4)))
        body = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 8)))
        title_versions = [(created, title)]
        body_versions = [(created, body)]
        if number in (2, 5, 8, 11, 14):
            title_versions.append(
                (
                    created + timedelta(minutes=30),
                    " ".join(rng.choice(WORDS) for _ in range(2)),
                )
            )
        if number in (3, 6, 9, 12):
            body_versions.append(
                (
                    created + timedelta(minutes=20),
                    " ".join(rng.choice(WORDS) for _ in range(3)),
                )
            )
        if number == 6:
            title_versions = [
                (created, "red_blue"),
                (created + timedelta(hours=5), "renamed"),
            ]
        specs.append(
            {
                "number": number,
                "created": created,
                "title": title_versions[-1][1],
                "body": body_versions[-1][1],
                "title_versions": title_versions,
                "body_versions": body_versions,
            }
        )
    return specs


def _build_fixture(engine: Engine) -> dict[str, RepositoryCorpus]:
    with Session(engine) as session, session.begin():
        for repository_owner, repository_name, seed in (
            ("org", "alpha", 20),
            ("org", "beta", 21),
        ):
            repository = Repository(
                node_id=f"R_{repository_name}",
                owner=repository_owner,
                name=repository_name,
            )
            session.add(repository)
            session.flush()
            issues: dict[int, Issue] = {}
            for spec in _fixture_issue_specs(seed):
                raw_number = spec["number"]
                assert isinstance(raw_number, int)
                number = raw_number
                issue = Issue(
                    repository_id=repository.id,
                    node_id=f"I_{repository_name}_{number}",
                    number=number,
                    title=str(spec["title"]),
                    body=str(spec["body"]),
                    state="OPEN",
                    state_reason=None,
                    labels=[],
                    created_at=spec["created"],
                    updated_at=spec["created"],
                    closed_at=None,
                    last_edited_at=None,
                    url=f"https://example.test/{repository_owner}/{repository_name}/issues/{number}",
                    title_recovery="recovered",
                    body_recovery="recovered",
                    content_digest=hashlib.sha256(
                        f"{repository_name}:{number}".encode()
                    ).hexdigest(),
                    upstream_status="present",
                    details_complete=True,
                    last_seen_at=spec["created"],
                )
                session.add(issue)
                session.flush()
                issues[number] = issue
                for field, source in (
                    ("title", "rename"),
                    ("body", "edit"),
                ):
                    points = spec[f"{field}_versions"]
                    assert isinstance(points, list)
                    for sequence, (at, text) in enumerate(points):
                        session.add(
                            IssueTextVersion(
                                issue_id=issue.id,
                                field=field,
                                valid_from=at,
                                text=text,
                                source="current" if sequence == 0 else source,
                                upstream_event_id=None,
                                is_gap=False,
                                version_key=f"{field}:{sequence}",
                                sequence=sequence,
                            )
                        )
            for source_number, target_number in ((6, 1), (9, 6), (12, 13), (13, 1), (14, 4)):
                target_issue = issues[target_number]
                session.add(
                    DuplicateLink(
                        duplicate_issue_id=issues[source_number].id,
                        record_key="issue_duplicate_of",
                        canonical_node_id=target_issue.node_id,
                        canonical_number=target_issue.number,
                        canonical_repository=f"{repository_owner}/{repository_name}",
                        canonical_created_at=target_issue.created_at,
                        target_kind="issue",
                        target_typename="Issue",
                        source="issue_duplicate_of",
                        evidence_event_id=None,
                        marked_at=None,
                        removed_at=None,
                        removed_event_id=None,
                        is_current=True,
                        marker_role="unknown",
                    )
                )
    return {repository: load_corpus(engine, repository) for repository in REPOSITORIES}


def _oracle_tokens(text: str, version: str) -> list[str]:
    """Small independent tokenizer for this fixture's vocabulary and red_blue."""

    tokens: list[str] = []
    for word in text.split():
        lowered = word.lower()
        tokens.append(_STEMMER.stemWord(lowered))
        if version == "B" and "_" in lowered:
            parts = [part for part in lowered.split("_") if part]
            if len(parts) > 1:
                tokens.extend(_STEMMER.stemWord(part) for part in parts)
    return tokens


def _creation_text(issue: IssueRecord, field: str) -> str:
    versions = issue.title_versions if field == "title" else issue.body_versions
    at_creation = [version for version in versions if version.valid_from == issue.created_at]
    chosen = min(at_creation, key=lambda version: version.sequence)
    return "" if chosen.is_gap or chosen.text is None else chosen.text


def _text_before(issue: IssueRecord, field: str, moment: datetime) -> str:
    versions = issue.title_versions if field == "title" else issue.body_versions
    applicable = [version for version in versions if version.valid_from < moment]
    if not applicable:
        return ""
    chosen = max(applicable, key=lambda version: (version.valid_from, version.sequence))
    return "" if chosen.is_gap or chosen.text is None else chosen.text


def _oracle_doc_tokens(
    issue: IssueRecord, setting: BM25Setting, *, snapshot: bool, moment: datetime
) -> list[str]:
    if snapshot:
        title_text = issue.current_title
        body_text = issue.current_body or ""
    else:
        title_text = _text_before(issue, "title", moment)
        body_text = _text_before(issue, "body", moment)
    title_tokens = _oracle_tokens(title_text, setting.tokenizer)
    if setting.index_mode == "title_only":
        return title_tokens
    assert setting.title_weight is not None
    return title_tokens * setting.title_weight + _oracle_tokens(body_text, setting.tokenizer)


def _oracle_rank(
    *,
    candidate_numbers: list[int],
    document_tokens: dict[int, list[str]],
    statistics_numbers: list[int],
    query_tokens: list[str],
    k1: float,
    b: float,
) -> list[int]:
    document_count = len(statistics_numbers)
    if document_count == 0:
        return []
    average_length = (
        sum(len(document_tokens[number]) for number in statistics_numbers) / document_count
    )
    counts = {number: Counter(document_tokens[number]) for number in statistics_numbers}
    terms = list(dict.fromkeys(query_tokens))
    frequencies = {
        term: sum(1 for number in statistics_numbers if term in counts[number]) for term in terms
    }
    scores: dict[int, float] = {}
    for number in candidate_numbers:
        score = 0.0
        for term in terms:
            tf = counts[number].get(term, 0)
            df = frequencies[term]
            if tf <= 0 or df <= 0 or average_length <= 0:
                continue
            idf = math.log(1.0 + (document_count - df + 0.5) / (df + 0.5))
            score += (
                idf * tf / (tf + k1 * (1.0 - b + b * len(document_tokens[number]) / average_length))
            )
        rounded = round(score, 4)
        if rounded > 0:
            scores[number] = rounded
    return sorted(scores, key=lambda number: (-scores[number], number))


def _oracle_outcomes(
    corpora: dict[str, RepositoryCorpus],
    dataset: EvaluationDataset,
    settings: tuple[BM25Setting, ...],
) -> dict[tuple[str, str, str, int, int], tuple[int | None, tuple[int, ...], int | None]]:
    queries = {(query.repository, query.number): query for query in dataset.queries}
    expected: dict[
        tuple[str, str, str, int, int], tuple[int | None, tuple[int, ...], int | None]
    ] = {}
    for mode in ("replay", "snapshot"):
        for form in ("title", "title_body"):
            for repository in REPOSITORIES:
                corpus = corpora[repository]
                repo_queries = sorted(
                    (query for key, query in queries.items() if key[0] == repository),
                    key=lambda query: query.number,
                )
                all_numbers = [issue.number for issue in corpus.issues]
                for index, setting in enumerate(settings):
                    snapshot_docs = {
                        issue.number: _oracle_doc_tokens(issue, setting, snapshot=True, moment=T0)
                        for issue in corpus.issues
                    }
                    for query in repo_queries:
                        issue = corpus.by_number[query.number]
                        candidates = [
                            candidate.number
                            for candidate in corpus.issues
                            if candidate.created_at < issue.created_at
                        ]
                        if mode == "snapshot":
                            docs = snapshot_docs
                            statistics_numbers = all_numbers
                        else:
                            docs = {
                                candidate.number: _oracle_doc_tokens(
                                    candidate,
                                    setting,
                                    snapshot=False,
                                    moment=issue.created_at,
                                )
                                for candidate in corpus.issues
                            }
                            statistics_numbers = candidates
                        text = _creation_text(issue, "title")
                        if form == "title_body":
                            text += "\n" + _creation_text(issue, "body")
                        ranked = _oracle_rank(
                            candidate_numbers=candidates,
                            document_tokens=docs,
                            statistics_numbers=statistics_numbers,
                            query_tokens=_oracle_tokens(text, setting.tokenizer),
                            k1=setting.k1,
                            b=setting.b,
                        )
                        expected[(mode, form, repository, index, query.number)] = (
                            next(
                                (
                                    rank
                                    for rank, number in enumerate(ranked, start=1)
                                    if number in query.earlier_cluster_members
                                ),
                                None,
                            ),
                            tuple(ranked[:10]),
                            next(
                                (
                                    rank
                                    for rank, number in enumerate(ranked, start=1)
                                    if number == query.direct_target
                                ),
                                None,
                            ),
                        )
    return expected


def _oracle_records(
    expected: dict[tuple[str, str, str, int, int], tuple[int | None, tuple[int, ...], int | None]],
    dataset: EvaluationDataset,
    mode: str,
    form: str,
    repository: str,
    index: int,
) -> list[tuple[int | None, int | None, bool, int]]:
    queries = sorted(
        (query for query in dataset.queries if query.repository == repository),
        key=lambda query: query.number,
    )
    return [
        (
            expected[(mode, form, repository, index, query.number)][0],
            expected[(mode, form, repository, index, query.number)][2],
            query.direct_target_earlier,
            query.cluster_id,
        )
        for query in queries
    ]


def _oracle_metrics(
    records: list[tuple[int | None, int | None, bool, int]],
) -> dict[str, int | float]:
    count = len(records)
    direct = sum(record[2] for record in records)
    return {
        "n": count,
        "hit_at_1": sum(record[0] is not None and record[0] <= 1 for record in records) / count,
        "hit_at_3": sum(record[0] is not None and record[0] <= 3 for record in records) / count,
        "hit_at_5": sum(record[0] is not None and record[0] <= 5 for record in records) / count,
        "hit_at_10": sum(record[0] is not None and record[0] <= 10 for record in records) / count,
        "mrr_at_10": sum(
            1.0 / record[0] if record[0] is not None and record[0] <= 10 else 0.0
            for record in records
        )
        / count,
        "direct_eligible_n": direct,
        "direct_hit_at_5": (
            sum(record[2] and record[1] is not None and record[1] <= 5 for record in records)
            / direct
            if direct
            else 0.0
        ),
    }


def _oracle_metric_values(
    records: list[tuple[int | None, int | None, bool, int]], metric: str
) -> list[float]:
    if metric.startswith("hit_at_"):
        limit = int(metric.removeprefix("hit_at_"))
        return [1.0 if record[0] is not None and record[0] <= limit else 0.0 for record in records]
    if metric == "mrr_at_10":
        return [
            1.0 / record[0] if record[0] is not None and record[0] <= 10 else 0.0
            for record in records
        ]
    if metric == "direct_hit_at_5":
        return [
            1.0 if record[2] and record[1] is not None and record[1] <= 5 else 0.0
            for record in records
        ]
    raise ValueError(metric)


def _oracle_compare(
    tuned: dict[str, list[tuple[int | None, int | None, bool, int]]],
    r0: dict[str, list[tuple[int | None, int | None, bool, int]]],
    metric: str,
) -> dict[str, Any]:
    repositories = sorted(tuned)
    if metric == "direct_hit_at_5":
        tuned = {
            repo: [record for record in records if record[2]] for repo, records in tuned.items()
        }
        r0 = {repo: [record for record in records if record[2]] for repo, records in r0.items()}
    rng = np.random.default_rng(20261224)
    points: dict[str, dict[str, float]] = {"a": {}, "b": {}}
    reps: dict[str, dict[str, np.ndarray]] = {"a": {}, "b": {}}
    numerators: dict[str, list[np.ndarray]] = {"a": [], "b": []}
    denominators: dict[str, list[np.ndarray]] = {"a": [], "b": []}
    value_lists: dict[str, list[float]] = {"a": [], "b": []}
    for repository in repositories:
        records_by_system = {"a": tuned[repository], "b": r0[repository]}
        cluster_ids = sorted({record[3] for record in records_by_system["a"]})
        draws = rng.multinomial(
            len(cluster_ids),
            np.full(len(cluster_ids), 1.0 / len(cluster_ids)),
            size=10_000,
        )
        for system in ("a", "b"):
            records = records_by_system[system]
            cluster_indices = np.asarray(
                [cluster_ids.index(record[3]) for record in records], dtype=np.int64
            )
            values = np.asarray(_oracle_metric_values(records, metric), dtype=float)
            sums = np.bincount(cluster_indices, weights=values, minlength=len(cluster_ids))
            sizes = np.bincount(cluster_indices, minlength=len(cluster_ids))
            numerator = draws @ sums
            denominator = draws @ sizes
            numerators[system].append(numerator)
            denominators[system].append(denominator)
            reps[system][repository] = numerator / denominator
            points[system][repository] = float(np.mean(values))
            value_lists[system].extend(values.tolist())
    result: dict[str, Any] = {}
    for system in ("a", "b"):
        pooled_reps = sum(numerators[system]) / sum(denominators[system])
        average_reps = np.mean([reps[system][repository] for repository in repositories], axis=0)
        pooled_point = float(np.mean(value_lists[system]))
        average_point = float(np.mean([points[system][repository] for repository in repositories]))
        result[system] = {
            "per_repository": {
                repository: {
                    "point": points[system][repository],
                    "interval": list(np.percentile(reps[system][repository], [2.5, 97.5])),
                }
                for repository in repositories
            },
            "pooled": {
                "point": pooled_point,
                "interval": list(np.percentile(pooled_reps, [2.5, 97.5])),
            },
            "average": {
                "point": average_point,
                "interval": list(np.percentile(average_reps, [2.5, 97.5])),
            },
        }
    pooled_displays = {}
    for system in ("a", "b"):
        pooled_reps = sum(numerators[system]) / sum(denominators[system])
        pooled_displays[system] = pooled_reps
    average_displays = {
        system: np.mean([reps[system][repository] for repository in repositories], axis=0)
        for system in ("a", "b")
    }
    result["difference"] = {
        "per_repository": {
            repository: {
                "point": points["a"][repository] - points["b"][repository],
                "interval": list(
                    np.percentile(
                        reps["a"][repository] - reps["b"][repository],
                        [2.5, 97.5],
                    )
                ),
            }
            for repository in repositories
        },
        "pooled": {
            "point": result["a"]["pooled"]["point"] - result["b"]["pooled"]["point"],
            "interval": list(
                np.percentile(
                    pooled_displays["a"] - pooled_displays["b"],
                    [2.5, 97.5],
                )
            ),
        },
        "average": {
            "point": result["a"]["average"]["point"] - result["b"]["average"]["point"],
            "interval": list(
                np.percentile(
                    average_displays["a"] - average_displays["b"],
                    [2.5, 97.5],
                )
            ),
        },
    }
    return result


def _assert_close(actual: Any, expected: Any, path: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert set(actual) == set(expected), (path, set(actual), set(expected))
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)), path
        assert len(actual) == len(expected), path
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected, strict=True)):
            _assert_close(actual_item, expected_item, f"{path}[{index}]")
        return
    if isinstance(expected, bool):
        assert actual is expected, path
        return
    if isinstance(expected, (int, float)):
        assert float(actual) == pytest.approx(float(expected), abs=1e-12, rel=1e-12), path
        return
    assert actual == expected, path


def test_real_evaluation_pipeline_on_two_invented_repositories(
    clean_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpora = _build_fixture(clean_db)
    assert sum(len(corpus.issues) for corpus in corpora.values()) == 28
    dataset = build_dataset(clean_db, name="tiny", extracted_at=T0 + timedelta(days=2))
    assert dataset.repositories.keys() == set(REPOSITORIES)
    assert len(dataset.queries) == 10
    assert {query.repository for query in dataset.queries} == set(REPOSITORIES)

    settings = all_settings()
    bootstrap_calls: list[dict[str, Any]] = []
    original_bootstrap = evaluation_runner.build_bootstrap_plans  # type: ignore[attr-defined]

    def record_bootstrap(*args: Any, **kwargs: Any) -> Any:
        bootstrap_calls.append({"args": args, "kwargs": kwargs})
        return original_bootstrap(*args, **kwargs)

    monkeypatch.setattr(evaluation_runner, "build_bootstrap_plans", record_bootstrap)
    result = run_evaluation(clean_db, dataset, tmp_path / "run", settings=settings)
    assert bootstrap_calls
    assert all(
        call["kwargs"].get("seed", BOOTSTRAP_SEED) == BOOTSTRAP_SEED
        and call["kwargs"].get("n_samples", BOOTSTRAP_SAMPLES) == BOOTSTRAP_SAMPLES
        for call in bootstrap_calls
    )
    assert len(result["aggregates"]) == len(settings) * 8
    assert len(result["selection"]["chosen_on"]) == 2

    # Basic structural checks on the written artifacts.
    saved = json.loads((tmp_path / "run" / "results.json").read_text())
    assert saved == result
    rows = [
        json.loads(line) for line in (tmp_path / "run" / "per-query.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(settings) * 2 * 2 * 2 * 5
    assert {row["mode"] for row in rows} == {"replay", "snapshot"}
    assert {row["query_form"] for row in rows} == {"title", "title_body"}

    expected = _oracle_outcomes(corpora, dataset, settings)
    actual = {
        (
            row["mode"],
            row["query_form"],
            row["repository"],
            row["setting_index"],
            row["issue_number"],
        ): (
            row["first_correct_rank"],
            tuple(row["top10"]),
            row["direct_target_rank"],
        )
        for row in rows
    }
    assert actual == expected

    # The fixture must actually distinguish original/current query title and
    # current/creation candidate body rather than accidentally produce equal ranks.
    query_six = corpora["org/alpha"].by_number[6]
    assert _creation_text(query_six, "title") == "red_blue"
    assert query_six.current_title == "renamed"
    wrong_query_ranked = _oracle_rank(
        candidate_numbers=[
            issue.number
            for issue in corpora["org/alpha"].issues
            if issue.created_at < query_six.created_at
        ],
        document_tokens={
            issue.number: _oracle_doc_tokens(
                issue,
                settings[36],
                snapshot=False,
                moment=query_six.created_at,
            )
            for issue in corpora["org/alpha"].issues
        },
        statistics_numbers=[
            issue.number
            for issue in corpora["org/alpha"].issues
            if issue.created_at < query_six.created_at
        ],
        query_tokens=_oracle_tokens(query_six.current_title, "B"),
        k1=settings[36].k1,
        b=settings[36].b,
    )
    assert tuple(wrong_query_ranked[:10]) != expected[("replay", "title", "org/alpha", 36, 6)][1]

    creation_body_corpora = {
        repository: RepositoryCorpus(
            repository,
            tuple(
                replace(issue, current_body=_creation_text(issue, "body"))
                for issue in corpus.issues
            ),
        )
        for repository, corpus in corpora.items()
    }
    wrong_body_expected = _oracle_outcomes(creation_body_corpora, dataset, settings)
    assert any(
        wrong_body_expected[key] != value
        for key, value in expected.items()
        if key[0] == "snapshot" and key[1] == "title_body"
    )

    for row in rows:
        assert row["eligible_forms"] == ["title", "title_body"]
        assert row["config_hash"] == settings[row["setting_index"]].config_hash

    # Every dimension of the setting must change at least one invented rank.
    vectors = {
        index: tuple(
            expected[(mode, form, repository, index, number)]
            for mode in ("replay", "snapshot")
            for form in ("title", "title_body")
            for repository in REPOSITORIES
            for number in range(1, 15)
            if (mode, form, repository, index, number) in expected
        )
        for index in range(len(settings))
    }
    assert len(set(vectors.values())) > 1
    for left, right in ((0, 36), (0, 9), (0, 3), (0, 1)):
        assert vectors[left] != vectors[right], (left, right)

    expected_metrics: dict[tuple[str, str, str, int], dict[str, int | float]] = {}
    expected_records: dict[
        tuple[str, str, str, int], list[tuple[int | None, int | None, bool, int]]
    ] = {}
    for mode in ("replay", "snapshot"):
        for form in ("title", "title_body"):
            for repository in REPOSITORIES:
                for setting_index in range(len(settings)):
                    records = _oracle_records(
                        expected, dataset, mode, form, repository, setting_index
                    )
                    expected_records[(mode, repository, form, setting_index)] = records
                    expected_metrics[(mode, repository, form, setting_index)] = _oracle_metrics(
                        records
                    )
    assert len(result["aggregates"]) == len(expected_metrics)
    for row in result["aggregates"]:
        key = (
            row["mode"],
            row["repository"],
            row["query_form"],
            row["setting_index"],
        )
        _assert_close(row["metrics"], expected_metrics[key], str(key))

    # The real benchmark must use the setting chosen on the *other* repository.
    chosen = {
        repository: result["selection"]["chosen_on"][repository]["setting_index"]
        for repository in REPOSITORIES
    }
    expected_chosen = {
        repository: min(
            range(len(settings)),
            key=lambda index: (
                -float(expected_metrics[("replay", repository, "title", index)]["hit_at_5"]),
                -float(expected_metrics[("replay", repository, "title", index)]["mrr_at_10"]),
                index,
            ),
        )
        for repository in REPOSITORIES
    }
    assert chosen == {"org/alpha": 39, "org/beta": 36}
    assert chosen == expected_chosen
    assert result["selection"]["final_setting_index"] == 39
    expected_final = min(
        range(len(settings)),
        key=lambda index: (
            -float(
                _oracle_metrics(
                    [
                        record
                        for repository in REPOSITORIES
                        for record in expected_records[("replay", repository, "title", index)]
                    ]
                )["hit_at_5"]
            ),
            -float(
                _oracle_metrics(
                    [
                        record
                        for repository in REPOSITORIES
                        for record in expected_records[("replay", repository, "title", index)]
                    ]
                )["mrr_at_10"]
            ),
            index,
        ),
    )
    assert expected_final == 39

    cross = {
        repository: expected_chosen[next(other for other in REPOSITORIES if other != repository)]
        for repository in REPOSITORIES
    }
    tuned_records = {
        repository: expected_records[("replay", repository, "title", cross[repository])]
        for repository in REPOSITORIES
    }
    r0_records = {
        repository: expected_records[("replay", repository, "title", 0)]
        for repository in REPOSITORIES
    }
    expected_main = _oracle_compare(tuned_records, r0_records, "hit_at_5")
    main = result["main_comparison"]
    _assert_close(
        main["systems"]["cross_scored_tuned"],
        expected_main["a"],
        "main.cross_scored_tuned",
    )
    _assert_close(main["systems"]["r0"], expected_main["b"], "main.r0")
    _assert_close(main["paired_difference"], expected_main["difference"], "main.difference")
    assert main["paired_difference"]["pooled"]["point"] == pytest.approx(
        expected_main["difference"]["pooled"]["point"], abs=1e-12
    )
    assert np.sign(main["paired_difference"]["pooled"]["point"]) == np.sign(
        expected_main["difference"]["pooled"]["point"]
    )

    for mode in ("replay", "snapshot"):
        for form in ("title", "title_body"):
            for metric in result["comparison_panel"][mode][form]:
                tuned_for_metric = {
                    repository: expected_records[(mode, repository, form, cross[repository])]
                    for repository in REPOSITORIES
                }
                r0_for_metric = {
                    repository: expected_records[(mode, repository, form, 0)]
                    for repository in REPOSITORIES
                }
                expected_cell = _oracle_compare(tuned_for_metric, r0_for_metric, metric)
                _assert_close(
                    result["comparison_panel"][mode][form][metric],
                    expected_cell,
                    f"comparison_panel.{mode}.{form}.{metric}",
                )
    for metric, expected_cell in result["comparison_panel"]["replay"]["title"].items():
        _assert_close(
            result["main_comparison"]["all_metrics"][metric],
            expected_cell,
            f"main.all_metrics.{metric}",
        )

    all_queries = {(query.repository, query.number): query for query in dataset.queries}
    cluster_counts = Counter((query.repository, query.cluster_id) for query in dataset.queries)
    largest = min(cluster_counts, key=lambda key: (-cluster_counts[key], key))
    without_largest = {
        key for key in all_queries if (key[0], all_queries[key].cluster_id) != largest
    }
    by_cluster: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for query in dataset.queries:
        by_cluster.setdefault((query.repository, query.cluster_id), []).append(
            (query.repository, query.number)
        )
    first_per_cluster = {min(keys) for keys in by_cluster.values()}
    assert len(without_largest) == 6
    assert first_per_cluster == {
        ("org/alpha", 6),
        ("org/alpha", 14),
        ("org/beta", 6),
        ("org/beta", 14),
    }

    def filtered(
        records: dict[str, list[tuple[int | None, int | None, bool, int]]],
        allowed: set[tuple[str, int]],
    ) -> dict[str, list[tuple[int | None, int | None, bool, int]]]:
        return {
            repository: [
                record
                for query, record in zip(
                    sorted(
                        (query for query in dataset.queries if query.repository == repository),
                        key=lambda query: query.number,
                    ),
                    records[repository],
                    strict=True,
                )
                if (repository, query.number) in allowed
            ]
            for repository in REPOSITORIES
        }

    for name, allowed in (
        ("without_largest_cluster", without_largest),
        ("first_query_of_each_cluster", first_per_cluster),
    ):
        expected_sensitivity = _oracle_compare(
            filtered(tuned_records, allowed), filtered(r0_records, allowed), "hit_at_5"
        )
        _assert_close(result["sensitivity"][name], expected_sensitivity, f"sensitivity.{name}")
    assert result["sensitivity"]["largest_cluster"] == {
        "repository": largest[0],
        "cluster_id": largest[1],
    }
    assert result["sensitivity"]["largest_cluster_queries"] == 4
    assert result["sensitivity"]["first_query_per_cluster_count"] == 4

    # Direct-target metrics use only queries whose direct target is earlier.
    direct_rows = [
        row
        for row in result["aggregates"]
        if row["mode"] == "replay" and row["query_form"] == "title" and row["setting_index"] == 0
    ]
    assert {row["repository"]: row["metrics"]["direct_eligible_n"] for row in direct_rows} == {
        "org/alpha": 4,
        "org/beta": 4,
    }
    assert (
        run_evaluation(clean_db, dataset, tmp_path / "parallel", settings=settings, workers=2)
        == result
    )


def test_replay_statistics_at_each_invented_query_time(clean_db: Engine) -> None:
    corpora = _build_fixture(clean_db)
    dataset = build_dataset(clean_db, name="tiny", extracted_at=T0 + timedelta(days=2))
    settings = all_settings()
    for repository in REPOSITORIES:
        corpus = corpora[repository]
        queries = sorted(
            (query for query in dataset.queries if query.repository == repository),
            key=lambda query: (corpus.by_number[query.number].created_at, query.number),
        )
        times = {corpus.by_number[query.number].created_at for query in queries}
        assert len(times) >= 4
        for setting in settings:
            state = ReplayState(corpus, setting)
            for query in queries:
                moment = corpus.by_number[query.number].created_at
                state.advance_before(moment)
                candidates = [issue for issue in corpus.issues if issue.created_at < moment]
                docs = {
                    issue.number: _oracle_doc_tokens(issue, setting, snapshot=False, moment=moment)
                    for issue in corpus.issues
                }
                expected_total = sum(len(docs[issue.number]) for issue in candidates)
                assert state.document_count == len(candidates)
                assert state.total_length == expected_total
                assert state.average_length == pytest.approx(
                    expected_total / len(candidates) if candidates else 0.0
                )
                for term in _oracle_tokens("red blue green", setting.tokenizer):
                    assert state.document_frequency(term) == sum(
                        term in docs[issue.number] for issue in candidates
                    )
                assert not state.contains(query.number)


def test_evaluation_fingerprint_changes_when_only_a_text_version_changes(
    clean_db: Engine, tmp_path: Path
) -> None:
    _build_fixture(clean_db)
    dataset = build_dataset(clean_db, name="tiny", extracted_at=T0 + timedelta(days=2))
    before = fingerprint_all(clean_db)["org/alpha"].fingerprint
    with Session(clean_db) as session, session.begin():
        version = session.scalar(select(IssueTextVersion).order_by(IssueTextVersion.id).limit(1))
        assert version is not None
        version.text = (version.text or "") + " changed-version-only"
    after = fingerprint_all(clean_db)["org/alpha"].fingerprint
    assert after != before
    with pytest.raises(IssueSenseError, match="fingerprint mismatch"):
        ensure_dataset_fingerprints(clean_db, dataset)
    with pytest.raises(IssueSenseError, match="fingerprint mismatch"):
        run_evaluation(clean_db, dataset, tmp_path / "refused")
