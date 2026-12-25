"""Run the frozen BM25 evaluation protocol and write deterministic evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.engine import Engine

from issuesense.evaluation.bm25 import BM25Setting, all_settings
from issuesense.evaluation.bootstrap import (
    build_bootstrap_plans,
    interval,
    pooled_replicates,
)
from issuesense.evaluation.corpus import RepositoryCorpus, load_corpus
from issuesense.evaluation.dataset import (
    QUERY_FORMS,
    EvaluationDataset,
    ensure_dataset_fingerprints,
)
from issuesense.evaluation.metrics import (
    QueryOutcome,
    aggregate_metrics,
    direct_hit_at_5,
    hit,
    reciprocal_rank_at_10,
)
from issuesense.evaluation.scoring import (
    replay_outcomes_for_settings_forms,
    snapshot_outcomes_for_settings,
)
from issuesense.evaluation.selection import cross_scored_choices, select_setting

MODES = ("replay", "snapshot")
METRICS = ("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10", "mrr_at_10", "direct_hit_at_5")
PROTOCOL_PATH = Path("eval/protocol-r2a.md")
_PARALLEL_INPUT: (
    tuple[
        dict[str, RepositoryCorpus],
        dict[str, tuple[Any, ...]],
        tuple[BM25Setting, ...],
    ]
    | None
) = None


def run_evaluation(
    engine: Engine,
    dataset: EvaluationDataset,
    output_dir: Path,
    *,
    settings: Sequence[BM25Setting] | None = None,
    write: bool = True,
    workers: int = 1,
    protocol_path: Path = PROTOCOL_PATH,
) -> dict[str, Any]:
    """Validate the frozen data and compute every result without text output."""

    ensure_dataset_fingerprints(engine, dataset)
    settings = tuple(all_settings() if settings is None else settings)
    if not settings:
        raise ValueError("at least one setting is required")
    repositories = sorted(dataset.repositories)
    corpora = {slug: load_corpus(engine, slug) for slug in repositories}
    queries_by_repository = {
        slug: tuple(query for query in dataset.queries if query.repository == slug)
        for slug in repositories
    }
    outcomes = _compute_outcomes(corpora, queries_by_repository, settings, workers=workers)
    aggregates = _aggregate_table(outcomes, settings, repositories)
    aggregate_lookup = {
        (row["mode"], row["repository"], row["query_form"], row["setting_index"]): row["metrics"]
        for row in aggregates
    }
    selection = _selection(dataset, settings, outcomes, aggregate_lookup, repositories)
    comparison = main_replay_metric_panel(outcomes, selection, repositories)
    main = _main_comparison(outcomes, selection, repositories)
    sensitivity = _sensitivity(outcomes, selection, dataset, repositories)

    result: dict[str, Any] = {
        "dataset": {
            "name": dataset.name,
            "extracted_at": dataset.extracted_at,
            "fingerprint_version": dataset.fingerprint_version,
            "fingerprints": {slug: dataset.repositories[slug].fingerprint for slug in repositories},
        },
        "settings": [
            {"index": index, "config_hash": setting.config_hash, **setting.as_dict()}
            for index, setting in enumerate(settings)
        ],
        "query_counts": _query_counts(dataset, repositories, outcomes),
        "aggregates": aggregates,
        "selection": selection,
        "comparison_panel": comparison,
        "main_comparison": main,
        "sensitivity": sensitivity,
        "notes": [
            "Cross-scored tuned BM25 uses the setting selected on the other repository.",
            "Intervals are 95% percentile cluster bootstraps: 10,000 samples, seed 20261224.",
            "Intervals do not include uncertainty from selecting settings.",
            "The two repositories share an organisation and are not independent outside samples.",
            "Everything except the prespecified main comparison is exploratory.",
        ],
    }
    if protocol_path.exists():
        result["protocol_sha256"] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if write:
        _write_artifacts(output_dir, outcomes, settings, result)
    return result


def _compute_outcomes(
    corpora: dict[str, RepositoryCorpus],
    queries_by_repository: dict[str, tuple[Any, ...]],
    settings: Sequence[BM25Setting],
    *,
    workers: int = 1,
) -> dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]]:
    workers = min(max(workers, 1), 4)
    tasks = [(repository, mode) for repository in sorted(corpora) for mode in MODES]
    if workers > 1 and len(tasks) > 1:
        try:
            context = multiprocessing.get_context("fork")
        except ValueError:  # pragma: no cover - non-POSIX-only fallback
            context = None
        if context is not None:
            return _compute_outcomes_in_parallel(
                corpora,
                queries_by_repository,
                tuple(settings),
                tasks,
                context,
                workers=workers,
            )
    return _compute_outcomes_sequential(corpora, queries_by_repository, settings, tasks)


def _compute_outcomes_sequential(
    corpora: dict[str, RepositoryCorpus],
    queries_by_repository: dict[str, tuple[Any, ...]],
    settings: Sequence[BM25Setting],
    tasks: Sequence[tuple[str, str]],
) -> dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]]:
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]] = {}
    for task in tasks:
        outcomes.update(_compute_outcome_task(task, corpora, queries_by_repository, settings))
    return outcomes


def _compute_outcome_task(
    task: tuple[str, str],
    corpora: dict[str, RepositoryCorpus] | None = None,
    queries_by_repository: dict[str, tuple[Any, ...]] | None = None,
    settings: Sequence[BM25Setting] | None = None,
) -> dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]]:
    if corpora is None or queries_by_repository is None or settings is None:
        assert _PARALLEL_INPUT is not None
        corpora, queries_by_repository, settings = _PARALLEL_INPUT
    repository, mode = task
    corpus = corpora[repository]
    queries = queries_by_repository[repository]
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]] = {}
    if mode == "replay":
        by_index = replay_outcomes_for_settings_forms(corpus, queries, settings, QUERY_FORMS)
    else:
        by_index = snapshot_outcomes_for_settings(corpus, queries, settings)
    for index, by_form in by_index.items():
        for form, values in by_form.items():
            outcomes[(mode, repository, form, index)] = tuple(
                sorted(values, key=lambda outcome: outcome.issue_number)
            )
    return outcomes


def _compute_outcomes_in_parallel(
    corpora: dict[str, RepositoryCorpus],
    queries_by_repository: dict[str, tuple[Any, ...]],
    settings: tuple[BM25Setting, ...],
    tasks: list[tuple[str, str]],
    context: Any,
    *,
    workers: int,
) -> dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]]:
    global _PARALLEL_INPUT
    _PARALLEL_INPUT = (corpora, queries_by_repository, settings)
    worker_count = min(workers - 1, len(tasks) - 1)
    pool = context.Pool(processes=worker_count)
    try:
        pending = [pool.apply_async(_compute_outcome_task, (task,)) for task in tasks[1:]]
        outcomes = _compute_outcome_task(tasks[0], corpora, queries_by_repository, settings)
        for item in pending:
            outcomes.update(item.get())
        return outcomes
    finally:
        pool.close()
        pool.join()
        _PARALLEL_INPUT = None


def _aggregate_table(
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]],
    settings: Sequence[BM25Setting],
    repositories: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for mode in MODES:
        for repository in repositories:
            for form in QUERY_FORMS:
                for index, setting in enumerate(settings):
                    values = outcomes[(mode, repository, form, index)]
                    rows.append(
                        {
                            "mode": mode,
                            "repository": repository,
                            "query_form": form,
                            "setting_index": index,
                            "config_hash": setting.config_hash,
                            "metrics": aggregate_metrics(values),
                        }
                    )
    return rows


def _selection(
    dataset: EvaluationDataset,
    settings: Sequence[BM25Setting],
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]],
    aggregate_lookup: dict[tuple[str, str, str, int], dict[str, Any]],
    repositories: Sequence[str],
) -> dict[str, Any]:
    chosen: dict[str, int] = {}
    for repository in repositories:
        scores = [
            (
                index,
                float(aggregate_lookup[("replay", repository, "title", index)]["hit_at_5"]),
                float(aggregate_lookup[("replay", repository, "title", index)]["mrr_at_10"]),
            )
            for index in range(len(settings))
        ]
        chosen[repository] = select_setting(scores)

    combined_scores: list[tuple[int, float, float]] = []
    for index in range(len(settings)):
        pooled_outcomes = tuple(
            outcome
            for repository in repositories
            for outcome in outcomes[("replay", repository, "title", index)]
        )
        pooled = aggregate_metrics(pooled_outcomes)
        combined_scores.append((index, float(pooled["hit_at_5"]), float(pooled["mrr_at_10"])))
    final_index = select_setting(combined_scores)
    cross = cross_scored_choices(chosen)
    return {
        "rule": "highest Replay title Hit@5, then higher MRR@10, then earliest setting index",
        "chosen_on": {repository: {"setting_index": index} for repository, index in chosen.items()},
        "cross_scored": {
            repository: {
                "setting_index": index,
                "chosen_on_other": next(other for other in repositories if other != repository),
            }
            for repository, index in cross.items()
        },
        "final_setting_index": final_index,
        "final_setting": {
            "index": final_index,
            "config_hash": settings[final_index].config_hash,
            **settings[final_index].as_dict(),
        },
    }


def _main_comparison(
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]],
    selection: dict[str, Any],
    repositories: Sequence[str],
) -> dict[str, Any]:
    cross = {
        repository: int(selection["cross_scored"][repository]["setting_index"])
        for repository in repositories
    }
    tuned = {
        repository: outcomes[("replay", repository, "title", cross[repository])]
        for repository in repositories
    }
    r0 = {repository: outcomes[("replay", repository, "title", 0)] for repository in repositories}
    hit_at_5 = _comparison_for_metric(tuned, r0, "hit_at_5")
    return {
        "metric": "hit_at_5",
        "mode": "replay",
        "query_form": "title",
        "systems": {
            "cross_scored_tuned": hit_at_5["a"],
            "r0": hit_at_5["b"],
        },
        "paired_difference": hit_at_5["difference"],
        "all_metrics": {metric: _comparison_for_metric(tuned, r0, metric) for metric in METRICS},
    }


def main_replay_metric_panel(
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]],
    selection: dict[str, Any],
    repositories: Sequence[str],
) -> dict[str, Any]:
    """Return intervals against the initial baseline for both modes and both query forms."""

    panel: dict[str, Any] = {}
    for mode in MODES:
        panel[mode] = {}
        for form in QUERY_FORMS:
            panel[mode][form] = {}
            for metric in METRICS:
                tuned = {
                    repository: outcomes[
                        (
                            mode,
                            repository,
                            form,
                            int(selection["cross_scored"][repository]["setting_index"]),
                        )
                    ]
                    for repository in repositories
                }
                r0 = {
                    repository: outcomes[(mode, repository, form, 0)] for repository in repositories
                }
                panel[mode][form][metric] = _comparison_for_metric(tuned, r0, metric)
    return panel


def _metric_value(outcome: QueryOutcome, metric: str) -> float:
    if metric == "hit_at_1":
        return float(hit(outcome, 1))
    if metric == "hit_at_3":
        return float(hit(outcome, 3))
    if metric == "hit_at_5":
        return float(hit(outcome, 5))
    if metric == "hit_at_10":
        return float(hit(outcome, 10))
    if metric == "mrr_at_10":
        return reciprocal_rank_at_10(outcome)
    if metric == "direct_hit_at_5":
        return float(direct_hit_at_5(outcome))
    raise ValueError(f"unknown metric: {metric}")


def _comparison_for_metric(
    tuned: dict[str, tuple[QueryOutcome, ...]],
    r0: dict[str, tuple[QueryOutcome, ...]],
    metric: str,
) -> dict[str, Any]:
    """Paired cluster bootstrap for tuned versus the initial baseline on one metric."""

    repositories = sorted(tuned)
    if any(
        [outcome.issue_number for outcome in tuned[repository]]
        != [outcome.issue_number for outcome in r0[repository]]
        for repository in repositories
    ):
        raise ValueError("tuned and initial-baseline outcome orders do not align")
    if metric == "direct_hit_at_5":
        filtered = {
            repository: tuple(
                outcome for outcome in tuned[repository] if outcome.direct_target_earlier
            )
            for repository in repositories
        }
        filtered_a = filtered
        filtered_b = {
            repository: tuple(
                outcome for outcome in r0[repository] if outcome.direct_target_earlier
            )
            for repository in repositories
        }
    else:
        filtered_a = tuned
        filtered_b = r0

    reference = [outcome for repository in repositories for outcome in filtered_a[repository]]
    if not reference:
        return {"a": {}, "b": {}, "difference": {}, "note": "no eligible outcomes"}
    plans = build_bootstrap_plans(reference)
    values_a = {
        repository: [_metric_value(outcome, metric) for outcome in filtered_a[repository]]
        for repository in repositories
    }
    values_b = {
        repository: [_metric_value(outcome, metric) for outcome in filtered_b[repository]]
        for repository in repositories
    }
    point_a = {
        repository: _point_metric(filtered_a[repository], metric) for repository in repositories
    }
    point_b = {
        repository: _point_metric(filtered_b[repository], metric) for repository in repositories
    }
    rep_a = {
        repository: plans[repository].replicate_metric(values_a[repository])
        for repository in repositories
    }
    rep_b = {
        repository: plans[repository].replicate_metric(values_b[repository])
        for repository in repositories
    }
    pooled_a = pooled_replicates(plans, values_a)
    pooled_b = pooled_replicates(plans, values_b)
    average_a = np.mean([rep_a[repository] for repository in repositories], axis=0)
    average_b = np.mean([rep_b[repository] for repository in repositories], axis=0)
    pooled_point_a = _point_metric(
        [outcome for repository in repositories for outcome in filtered_a[repository]], metric
    )
    pooled_point_b = _point_metric(
        [outcome for repository in repositories for outcome in filtered_b[repository]], metric
    )
    average_point_a = float(np.mean([point_a[repository] for repository in repositories]))
    average_point_b = float(np.mean([point_b[repository] for repository in repositories]))

    def system_block(
        points: dict[str, float],
        reps: dict[str, np.ndarray],
        pooled_point: float,
        pooled_rep: np.ndarray,
        average_point: float,
        average_rep: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "per_repository": {
                repository: {
                    "point": points[repository],
                    "interval": list(interval(reps[repository])),
                }
                for repository in repositories
            },
            "pooled": {"point": pooled_point, "interval": list(interval(pooled_rep))},
            "average": {"point": average_point, "interval": list(interval(average_rep))},
        }

    difference_points = {
        repository: point_a[repository] - point_b[repository] for repository in repositories
    }
    return {
        "a": system_block(point_a, rep_a, pooled_point_a, pooled_a, average_point_a, average_a),
        "b": system_block(point_b, rep_b, pooled_point_b, pooled_b, average_point_b, average_b),
        "difference": {
            "per_repository": {
                repository: {
                    "point": difference_points[repository],
                    "interval": list(interval(rep_a[repository] - rep_b[repository])),
                }
                for repository in repositories
            },
            "pooled": {
                "point": pooled_point_a - pooled_point_b,
                "interval": list(interval(pooled_a - pooled_b)),
            },
            "average": {
                "point": average_point_a - average_point_b,
                "interval": list(interval(average_a - average_b)),
            },
        },
    }


def _point_metric(outcomes: Sequence[QueryOutcome], metric: str) -> float:
    if not outcomes:
        return 0.0
    values = [_metric_value(outcome, metric) for outcome in outcomes]
    return float(sum(values) / len(values))


def _sensitivity(
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]],
    selection: dict[str, Any],
    dataset: EvaluationDataset,
    repositories: Sequence[str],
) -> dict[str, Any]:
    cross = {
        repository: int(selection["cross_scored"][repository]["setting_index"])
        for repository in repositories
    }
    tuned = {
        repository: outcomes[("replay", repository, "title", cross[repository])]
        for repository in repositories
    }
    r0 = {repository: outcomes[("replay", repository, "title", 0)] for repository in repositories}
    cluster_counts = Counter((query.repository, query.cluster_id) for query in dataset.queries)
    largest_cluster = min(cluster_counts, key=lambda item: (-cluster_counts[item], item))
    cluster_keys: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for query in dataset.queries:
        cluster_keys.setdefault((query.repository, query.cluster_id), []).append(
            (query.repository, query.number)
        )
    first_of_cluster_keys = {min(keys) for keys in cluster_keys.values()}
    all_keys = {(query.repository, query.number) for query in dataset.queries}
    without_largest = all_keys - {
        (query.repository, query.number)
        for query in dataset.queries
        if (query.repository, query.cluster_id) == largest_cluster
    }
    result: dict[str, Any] = {}
    for name, keys in (
        ("without_largest_cluster", without_largest),
        ("first_query_of_each_cluster", first_of_cluster_keys),
    ):
        selected_tuned = {
            repository: tuple(
                outcome
                for outcome in tuned[repository]
                if (repository, outcome.issue_number) in keys
            )
            for repository in repositories
        }
        selected_r0 = {
            repository: tuple(
                outcome for outcome in r0[repository] if (repository, outcome.issue_number) in keys
            )
            for repository in repositories
        }
        result[name] = _comparison_for_metric(selected_tuned, selected_r0, "hit_at_5")
    result["largest_cluster"] = {
        "repository": largest_cluster[0],
        "cluster_id": largest_cluster[1],
    }
    result["largest_cluster_queries"] = cluster_counts[largest_cluster]
    result["first_query_per_cluster_count"] = len(first_of_cluster_keys)
    return result


def _query_counts(
    dataset: EvaluationDataset,
    repositories: Sequence[str],
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]],
) -> dict[str, Any]:
    return {
        "queries": {
            repository: len([query for query in dataset.queries if query.repository == repository])
            for repository in repositories
        },
        "eligible_forms": {
            repository: {
                form: sum(
                    form in query.eligible_forms
                    for query in dataset.queries
                    if query.repository == repository
                )
                for form in QUERY_FORMS
            }
            for repository in repositories
        },
        "outcomes_per_setting": {
            repository: {
                form: len(outcomes[(("replay"), repository, form, 0)]) for form in QUERY_FORMS
            }
            for repository in repositories
        },
        "excluded_sources": list(dataset.excluded_sources),
    }


def _write_artifacts(
    output_dir: Path,
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]],
    settings: Sequence[BM25Setting],
    result: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.joinpath("results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    rows = []
    for mode in MODES:
        for form in QUERY_FORMS:
            for repository in sorted({key[1] for key in outcomes if key[0] == mode}):
                for index, setting in enumerate(settings):
                    for outcome in outcomes[(mode, repository, form, index)]:
                        rows.append(
                            {
                                "mode": mode,
                                "query_form": form,
                                "setting_index": index,
                                "config_hash": setting.config_hash,
                                "repository": repository,
                                "issue_number": outcome.issue_number,
                                "eligible_forms": list(outcome.eligible_forms),
                                "first_correct_rank": outcome.first_correct_rank,
                                "top10": list(outcome.top10),
                                "direct_target_rank": outcome.direct_target_rank,
                                "direct_target_earlier": outcome.direct_target_earlier,
                            }
                        )
    with output_dir.joinpath("per-query.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
