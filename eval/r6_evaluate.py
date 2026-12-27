"""Evaluate the four frozen R6 systems from stored vectors, after the data freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from r6_dataset import exclusion_summary, load_frozen_dataset
from r6_db import require_r6_database
from r6_decide import decide_from_results
from r6_freeze import guard_for_scoring
from r6_guard import protocol_sha256

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import (
    DenseIndex,
    dense_index_config,
    index_key_for_config,
    load_dense_index,
)
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.texts import creation_query_text, document_text_at
from issuesense.evaluation.bm25 import all_settings
from issuesense.evaluation.corpus import RepositoryCorpus, load_corpus
from issuesense.evaluation.dataset import EvaluationDataset, ensure_dataset_fingerprints
from issuesense.evaluation.metrics import QueryOutcome, aggregate_metrics, hit
from issuesense.evaluation.r2b import (
    bm25_top_lists,
    candidate_dense_documents,
    dense_outcomes,
    hybrid_outcomes,
    hybrid_settings,
)
from issuesense.evaluation.runner import _comparison_for_metric
from issuesense.evaluation.scoring import (
    replay_outcomes_for_settings_forms,
    snapshot_outcomes_for_settings,
)

FINAL_SETTINGS = Path("eval/final-settings-r2b.json")
INDEX_ROOT = Path("data/embeddings")
SYSTEMS = ("r0", "bm25_60", "dense_1", "hybrid_13")
MODES = ("replay", "snapshot")
FORMS = ("title", "title_body")
METRICS = ("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10", "mrr_at_10", "direct_hit_at_5")
METRIC_AVERAGE_KEYS = METRICS
TRAINING_LIMIT = (
    "The encoders were trained by others on public data; whether issues of the three "
    "repositories were in that training data is unknown. BM25 cannot have this advantage."
)


def _unavailable(n: int, reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "n": n, "reason": reason}


def _confirmatory_flags(
    primary_interval: Sequence[float], secondary_interval: Sequence[float]
) -> tuple[bool, bool]:
    """Primary first; the secondary claim is allowed only if the primary gate is open."""

    primary_confirmed = bool(primary_interval and primary_interval[0] > 0)
    secondary_confirmed = bool(
        primary_confirmed and secondary_interval and secondary_interval[0] > 0
    )
    return primary_confirmed, secondary_confirmed


def _average(per_repository: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    repositories = sorted(per_repository)
    if any(per_repository[repo].get("status") == "unavailable" for repo in repositories):
        return _unavailable(0, "unweighted average unavailable: a repository has no observations")
    return {
        metric: sum(float(per_repository[repo][metric]) for repo in repositories)
        / len(repositories)
        for metric in METRIC_AVERAGE_KEYS
    }


def _summary(outcomes: Mapping[str, tuple[QueryOutcome, ...]]) -> dict[str, Any]:
    per_repository: dict[str, Any] = {}
    for repo, values in outcomes.items():
        per_repository[repo] = (
            aggregate_metrics(values)
            if values
            else _unavailable(0, "no eligible observations for this metric panel")
        )
    pooled_values = tuple(value for values in outcomes.values() for value in values)
    pooled = (
        aggregate_metrics(pooled_values)
        if pooled_values
        else _unavailable(0, "no eligible observations for this metric panel")
    )
    return {
        "per_repository": per_repository,
        "pooled": pooled,
        "average": _average(per_repository),
    }


def _aligned(values: Sequence[QueryOutcome]) -> tuple[QueryOutcome, ...]:
    return tuple(sorted(values, key=lambda outcome: outcome.issue_number))


def _load_outcomes(
    dataset: EvaluationDataset,
    corpora: dict[str, RepositoryCorpus],
    index_root: Path,
) -> tuple[
    dict[str, dict[str, dict[str, dict[str, tuple[QueryOutcome, ...]]]]],
    dict[str, Any],
]:
    repositories = sorted(dataset.repositories)
    bm25_settings = all_settings(("A", "B2"))
    setting_0 = bm25_settings[0]
    setting_60 = bm25_settings[60]

    bm25: dict[int, dict[str, dict[str, dict[str, tuple[QueryOutcome, ...]]]]] = {
        index: {mode: {form: {} for form in FORMS} for mode in MODES} for index in (0, 60)
    }
    for repo in repositories:
        corpus = corpora[repo]
        corpus_queries = tuple(q for q in dataset.queries if q.repository == repo)
        for index, bm25_setting in ((0, setting_0), (60, setting_60)):
            replay = replay_outcomes_for_settings_forms(
                corpus, corpus_queries, (bm25_setting,), FORMS
            )[0]
            snapshot = snapshot_outcomes_for_settings(corpus, corpus_queries, (bm25_setting,))[0]
            for form in FORMS:
                bm25[index]["replay"][form][repo] = _aligned(replay[form])
                bm25[index]["snapshot"][form][repo] = _aligned(snapshot[form])

    indexes: dict[int, DenseIndex] = {}
    for setting in DENSE_SETTINGS:
        if setting.index in (1, 3):
            config = dense_index_config(setting, setting.model_spec)
            indexes[setting.index] = load_dense_index(index_root, config)
    dense_raw, dense_tops = dense_outcomes(corpora, dataset, indexes)
    dense: dict[int, dict[str, dict[str, dict[str, tuple[QueryOutcome, ...]]]]] = {
        index: {
            mode: {
                form: {repo: dense_raw[(index, mode, form, repo)] for repo in repositories}
                for form in FORMS
            }
            for mode in MODES
        }
        for index in (1, 3)
    }

    dense_keys = {
        setting.index: index_key_for_config(dense_index_config(setting, setting.model_spec))
        for setting in DENSE_SETTINGS
    }
    definitions = hybrid_settings(
        bm25_config_hash=setting_60.config_hash, dense_index_keys=dense_keys
    )
    hybrid_setting = next(item for item in definitions if item.index == 13)
    bm25_lists = bm25_top_lists(corpora, dataset, setting_60, limit=100)
    hybrid_raw = hybrid_outcomes(dataset, bm25_lists, dense_tops, (hybrid_setting,))
    hybrid = {
        mode: {
            form: {repo: hybrid_raw[(13, mode, form, repo)] for repo in repositories}
            for form in FORMS
        }
        for mode in MODES
    }

    systems: dict[str, dict[str, dict[str, dict[str, tuple[QueryOutcome, ...]]]]] = {
        "r0": bm25[0],
        "bm25_60": bm25[60],
        "dense_1": dense[1],
        "hybrid_13": hybrid,
    }
    for mode in MODES:
        for form in FORMS:
            for repo in repositories:
                expected = [
                    outcome.issue_number for outcome in systems["bm25_60"][mode][form][repo]
                ]
                for system in SYSTEMS:
                    assert [
                        outcome.issue_number for outcome in systems[system][mode][form][repo]
                    ] == expected
    config = {
        "r0": {"bm25_setting_index": 0, "config_hash": setting_0.config_hash},
        "bm25_60": {"bm25_setting_index": 60, "config_hash": setting_60.config_hash},
        "dense_1": {"dense_setting_index": 1, "index_key": indexes[1].index_key},
        "hybrid_13": {
            "dense_setting_index": 3,
            "bm25_setting_index": 60,
            "k": 20,
            "depth": 100,
            "config_hash": hybrid_setting.config_hash,
        },
    }
    final = json.loads(FINAL_SETTINGS.read_text(encoding="utf-8"))
    if (
        config["bm25_60"]["config_hash"] != final["bm25"]["config_hash"]
        or config["dense_1"]["index_key"] != final["dense"]["index_key"]
        or config["hybrid_13"]["config_hash"] != final["hybrid"]["config_hash"]
        or config["hybrid_13"]["dense_setting_index"] != final["hybrid"]["dense_index"]
    ):
        raise ValueError("the evaluated systems do not match eval/final-settings-r2b.json")
    return systems, config


def _filter_outcomes(
    values: Mapping[str, tuple[QueryOutcome, ...]], allowed: set[tuple[str, int]]
) -> dict[str, tuple[QueryOutcome, ...]]:
    return {
        repo: tuple(outcome for outcome in outcomes if (repo, outcome.issue_number) in allowed)
        for repo, outcomes in values.items()
    }


def _wins_losses(
    dense: Mapping[str, tuple[QueryOutcome, ...]],
    bm25: Mapping[str, tuple[QueryOutcome, ...]],
) -> dict[str, Any]:
    wins: list[dict[str, object]] = []
    losses: list[dict[str, object]] = []
    ties = 0
    for repo in sorted(dense):
        by_number = {outcome.issue_number: outcome for outcome in bm25[repo]}
        for outcome in dense[repo]:
            other = by_number[outcome.issue_number]
            dense_hit = outcome.first_correct_rank is not None and outcome.first_correct_rank <= 5
            bm25_hit = other.first_correct_rank is not None and other.first_correct_rank <= 5
            if dense_hit and not bm25_hit:
                wins.append({"repository": repo, "number": outcome.issue_number})
            elif bm25_hit and not dense_hit:
                losses.append({"repository": repo, "number": outcome.issue_number})
            else:
                ties += 1
    return {
        "wins": {"count": len(wins), "issues": wins},
        "losses": {"count": len(losses), "issues": losses},
        "ties": ties,
    }


def _sensitivity(
    dataset: EvaluationDataset,
    dense: Mapping[str, tuple[QueryOutcome, ...]],
    bm25: Mapping[str, tuple[QueryOutcome, ...]],
    form: str,
) -> dict[str, Any]:
    eligible = [q for q in dataset.queries if form in q.eligible_forms]
    counts: dict[tuple[str, int], int] = Counter(
        (query.repository, query.cluster_id) for query in eligible
    )
    largest = min(counts, key=lambda key: (-counts[key], key))
    without_largest = {
        (q.repository, q.number) for q in eligible if (q.repository, q.cluster_id) != largest
    }
    first: set[tuple[str, int]] = set()
    members: dict[tuple[str, int], list[int]] = defaultdict(list)
    for query in eligible:
        members[(query.repository, query.cluster_id)].append(query.number)
    for key, numbers in members.items():
        first.add((key[0], min(numbers)))
    scopes = {
        "without_largest_cluster": without_largest,
        "first_query_of_each_cluster": first,
    }
    output: dict[str, Any] = {
        "largest_cluster": {
            "repository": largest[0],
            "cluster_id": largest[1],
            "eligible_queries": counts[largest],
        },
        "first_query_of_each_cluster_count": len(first),
    }
    for name, allowed in scopes.items():
        a = _filter_outcomes(dense, allowed)
        b = _filter_outcomes(bm25, allowed)
        output[name] = {
            "n": sum(len(values) for values in a.values()),
            **_comparison_for_metric(a, b, "hit_at_5"),
        }
    return output


def _counts(dataset: EvaluationDataset, corpora: Mapping[str, RepositoryCorpus]) -> dict[str, Any]:
    repositories = sorted(dataset.repositories)
    query_counts = Counter(query.repository for query in dataset.queries)
    clusters = {(query.repository, query.cluster_id) for query in dataset.queries}
    forms = {form: sum(form in q.eligible_forms for q in dataset.queries) for form in FORMS}
    text_sets = {
        form: {
            creation_query_text(corpora[query.repository].by_number[query.number], form)
            for query in dataset.queries
            if form in query.eligible_forms
        }
        for form in FORMS
    }
    return {
        "queries": len(dataset.queries),
        "queries_by_repository": dict(sorted(query_counts.items())),
        "query_forms": forms,
        "unique_query_texts": {form: len(values) for form, values in text_sets.items()},
        "clusters": len(clusters),
        "clusters_by_repository": {
            repo: len({c for r, c in clusters if r == repo}) for repo in repositories
        },
    }


def _length_summary(values: Sequence[int]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.int64)
    if not len(array):
        return {
            "n": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0,
            "le_512": 0,
            "513_2048": 0,
            "gt_2048": 0,
        }
    percentiles = np.percentile(array, [50, 90, 95])
    return {
        "n": len(array),
        "mean": float(np.mean(array)),
        "p50": float(percentiles[0]),
        "p90": float(percentiles[1]),
        "p95": float(percentiles[2]),
        "max": int(np.max(array)),
        "le_512": int(np.sum(array <= 512)),
        "513_2048": int(np.sum((array > 512) & (array <= 2048))),
        "gt_2048": int(np.sum(array > 2048)),
    }


def _token_lengths(texts: Sequence[str]) -> list[int]:
    from transformers import AutoTokenizer

    from issuesense.embeddings.registry import MODEL_SPECS, get_models_dir

    spec = MODEL_SPECS["granite"]
    tokenizer = AutoTokenizer.from_pretrained(
        str(get_models_dir() / spec.folder),
        local_files_only=True,
        trust_remote_code=False,
    )
    lengths: list[int] = []
    for start in range(0, len(texts), 32):
        encoded = tokenizer(
            list(texts[start : start + 32]), truncation=False, padding=False, verbose=False
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def _length_reports(
    dataset: EvaluationDataset, corpora: Mapping[str, RepositoryCorpus]
) -> dict[str, Any]:
    repositories = sorted(dataset.repositories)
    query_keys: dict[str, dict[str, list[str]]] = {form: {} for form in FORMS}
    for form in FORMS:
        for repo in repositories:
            corpus = corpora[repo]
            query_keys[form][repo] = [
                creation_query_text(corpus.by_number[query.number], form)
                for query in dataset.queries
                if query.repository == repo and form in query.eligible_forms
            ]
    answers: dict[str, list[str]] = {repo: [] for repo in repositories}
    for query in dataset.queries:
        corpus = corpora[query.repository]
        reference = (
            query.direct_target
            if query.direct_target_earlier
            else min(query.earlier_cluster_members)
        )
        answers[query.repository].append(
            document_text_at(corpus.by_number[reference], corpus.by_number[query.number].created_at)
        )
    queries: dict[str, Any] = {}
    for form in FORMS:
        per_repo: dict[str, Any] = {}
        pooled_values: list[int] = []
        for repo in repositories:
            values = _token_lengths(query_keys[form][repo])
            pooled_values.extend(values)
            per_repo[repo] = _length_summary(values)
        queries[form] = {"per_repository": per_repo, "pooled": _length_summary(pooled_values)}
    answer_report: dict[str, Any] = {"per_repository": {}, "pooled": _length_summary([])}
    pooled_answers: list[int] = []
    for repo in repositories:
        values = _token_lengths(answers[repo])
        pooled_answers.extend(values)
        answer_report["per_repository"][repo] = _length_summary(values)
    answer_report["pooled"] = _length_summary(pooled_answers)
    return {
        "tokenizer": "granite",
        "span": "full untruncated token count including special tokens",
        "queries": queries,
        "reference_answer": answer_report,
    }


def _outcome_rows(systems: Mapping[str, Any], dataset: EvaluationDataset) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for system in SYSTEMS:
        for mode in MODES:
            for form in FORMS:
                for repo in sorted(dataset.repositories):
                    for outcome in systems[system][mode][form][repo]:
                        rows.append(
                            {
                                "system": system,
                                "mode": mode,
                                "query_form": form,
                                "repository": outcome.repository,
                                "issue_number": outcome.issue_number,
                                "eligible_forms": list(outcome.eligible_forms),
                                "direct_target_earlier": outcome.direct_target_earlier,
                                "first_correct_rank": outcome.first_correct_rank,
                                "direct_target_rank": outcome.direct_target_rank,
                                "top10": list(outcome.top10),
                                "config_hash": outcome.config_hash,
                            }
                        )
    rows.sort(
        key=lambda row: (
            SYSTEMS.index(row["system"]),
            MODES.index(row["mode"]),
            FORMS.index(row["query_form"]),
            row["repository"],
            row["issue_number"],
        )
    )
    return rows


def _long_error_report(
    dataset: EvaluationDataset,
    corpora: dict[str, RepositoryCorpus],
    index_root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Frozen-pattern long errors, using the existing R2b helpers and rankings."""

    from r2b_long_error import _bm25_lists, _dense_lists, _outcome

    from issuesense.evaluation.long_error import select_long_error_queries
    from issuesense.evaluation.r2b import candidate_dense_documents
    from issuesense.retrieval.hybrid import rrf_fuse

    selection = select_long_error_queries(dataset, corpora)
    result: dict[str, Any] = {
        "selected_total": len(selection.queries),
        "cap_applied": selection.cap_applied,
        "cap_original_total": selection.cap_original_total,
        "selected_by_repository": selection.selected_by_repository,
        "eligible_by_repository": selection.eligible_by_repository,
        "no_body_by_repository": selection.no_body_by_repository,
        "first_pattern_by_repository": selection.first_pattern_by_repository,
        "too_short_by_repository": selection.too_short_by_repository,
    }
    if len(selection.queries) < 20:
        result["scored"] = False
        result["note"] = "fewer than 20 selected long-error queries; counts only"
        return result
    result["scored"] = True
    queries = selection.queries
    bm25_settings = all_settings(("A", "B2"))
    setting_0 = bm25_settings[0]
    setting_60 = bm25_settings[60]
    dense_indexes: dict[int, DenseIndex] = {}
    for setting in DENSE_SETTINGS:
        if setting.index in (1, 3):
            dense_indexes[setting.index] = load_dense_index(
                index_root, dense_index_config(setting, setting.model_spec)
            )
    documents = candidate_dense_documents(corpora, dataset)
    bm25_0 = _bm25_lists(dataset, corpora, queries, setting_0)
    bm25_60 = _bm25_lists(dataset, corpora, queries, setting_60)
    dense_lists = _dense_lists(dense_indexes, dataset, documents, queries)
    systems: dict[str, dict[str, Any]] = {
        "r0": {"replay": defaultdict(list), "snapshot": defaultdict(list)},
        "bm25_60": {"replay": defaultdict(list), "snapshot": defaultdict(list)},
        "dense_1": {"replay": defaultdict(list), "snapshot": defaultdict(list)},
        "hybrid_13": {"replay": defaultdict(list), "snapshot": defaultdict(list)},
    }
    for query in queries:
        for mode in MODES:
            bm0 = bm25_0[(mode, query.repository, str(query.number))]
            bm60 = bm25_60[(mode, query.repository, str(query.number))]
            dense1 = dense_lists[(1, mode, query.repository, query.number)]
            dense3 = dense_lists[(3, mode, query.repository, query.number)]
            fused = rrf_fuse(bm60, dense3, k=20, depth=100)
            systems["r0"][mode][query.repository].append(
                _outcome(query, bm0, str(config["r0"]["config_hash"]))
            )
            systems["bm25_60"][mode][query.repository].append(
                _outcome(query, bm60, str(config["bm25_60"]["config_hash"]))
            )
            systems["dense_1"][mode][query.repository].append(
                _outcome(query, dense1, str(config["dense_1"]["index_key"]))
            )
            systems["hybrid_13"][mode][query.repository].append(
                _outcome(query, fused, str(config["hybrid_13"]["config_hash"]))
            )
    result["systems"] = {
        system: {
            mode: _summary({repo: tuple(values) for repo, values in by_repo.items()})
            for mode, by_repo in by_mode.items()
        }
        for system, by_mode in systems.items()
    }
    return result


def _hit_counts(
    dense: Mapping[str, tuple[QueryOutcome, ...]],
    bm25: Mapping[str, tuple[QueryOutcome, ...]],
) -> dict[str, Any]:
    repositories = sorted(dense)
    dense_hits = {repo: sum(hit(outcome, 5) for outcome in dense[repo]) for repo in repositories}
    bm25_hits = {repo: sum(hit(outcome, 5) for outcome in bm25[repo]) for repo in repositories}
    queries = {repo: len(dense[repo]) for repo in repositories}
    return {
        "dense": {"per_repository": dense_hits, "pooled": sum(dense_hits.values())},
        "bm25": {"per_repository": bm25_hits, "pooled": sum(bm25_hits.values())},
        "queries": {"per_repository": queries, "pooled": sum(queries.values())},
    }


def _history_impact(
    dataset: EvaluationDataset,
    corpora: Mapping[str, RepositoryCorpus],
    legacy_corpora: Mapping[str, RepositoryCorpus] | None,
) -> dict[str, Any]:
    if legacy_corpora is None:
        return {"status": "not_applicable_legacy"}
    old_docs = candidate_dense_documents(dict(legacy_corpora), dataset)
    new_docs = candidate_dense_documents(dict(corpora), dataset)
    pairs = 0
    queries: set[tuple[str, int]] = set()
    candidates: set[tuple[str, int]] = set()
    for query in dataset.queries:
        old_row = old_docs[(query.repository, query.number, "replay")]
        new_row = new_docs[(query.repository, query.number, "replay")]
        for number, old_digest, new_digest in zip(
            old_row.numbers.tolist(), old_row.digests, new_row.digests, strict=True
        ):
            if old_digest == new_digest:
                continue
            pairs += 1
            queries.add((query.repository, query.number))
            candidates.add((query.repository, int(number)))
    reports = [corpus.history_report or {} for corpus in corpora.values()]
    affected_fields = 0
    only_original = 0
    for report in reports:
        affected = report.get("affected_fields", 0)
        original = report.get("limit_100_fields", 0)
        if isinstance(affected, int):
            affected_fields += affected
        if isinstance(original, int):
            only_original += original
    return {
        "affected_fields": affected_fields,
        "only_original_fields": only_original,
        "affected_candidate_documents": pairs,
        "distinct_affected_candidate_issues": len(candidates),
        "affected_evaluation_queries": len(queries),
        "definition": (
            "candidate documents are replay query-candidate pairs whose document digest "
            "differs from the legacy-history corpus; distinct affected candidate issues "
            "and evaluation queries are counted separately"
        ),
    }


def build_results(
    dataset: EvaluationDataset,
    index_root: Path,
    *,
    history_rule: str = "r6",
    reference_confirmations: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute every R6 outcome and all report sections before any result is written."""

    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    ensure_dataset_fingerprints(engine, dataset)
    confirmations = reference_confirmations
    if confirmations is None:
        confirmations = {
            str(item.get("old")): str(item.get("new"))
            for item in dataset.reference_confirmations
            if item.get("old") and item.get("new")
        }
    corpora = {
        repo: load_corpus(
            engine,
            repo,
            history_rule=history_rule,
            reference_confirmations=confirmations,
        )
        for repo in sorted(dataset.repositories)
    }
    legacy_corpora = None
    if history_rule == "r6":
        legacy_corpora = {
            repo: load_corpus(engine, repo, history_rule="legacy")
            for repo in sorted(dataset.repositories)
        }
    history_impact = _history_impact(dataset, corpora, legacy_corpora)
    engine.dispose()
    systems, config = _load_outcomes(dataset, corpora, index_root)

    metrics: dict[str, Any] = {}
    for system in SYSTEMS:
        metrics[system] = {mode: {form: {} for form in FORMS} for mode in MODES}
        for mode in MODES:
            for form in FORMS:
                metrics[system][mode][form] = _summary(systems[system][mode][form])

    panels: dict[str, Any] = {}
    for mode in MODES:
        panels[mode] = {}
        for form in FORMS:
            panels[mode][form] = {}
            for metric in METRICS:
                panel = _comparison_for_metric(
                    systems["dense_1"][mode][form],
                    systems["bm25_60"][mode][form],
                    metric,
                )
                if "difference" not in panel or not panel["difference"]:
                    frozen = sum(len(values) for values in systems["dense_1"][mode][form].values())
                    panel = {
                        "a": panel.get("a", {}),
                        "b": panel.get("b", {}),
                        "difference": {},
                        **_unavailable(
                            frozen, panel.get("note", "no eligible observations for this panel")
                        ),
                    }
                panels[mode][form][metric] = panel

    primary_panel = panels["replay"]["title"]["hit_at_5"]
    secondary_panel = panels["replay"]["title_body"]["hit_at_5"]
    primary = {
        "name": "dense_1_minus_bm25_60",
        "metric": "hit_at_5",
        "mode": "replay",
        "form": "title",
        "difference": primary_panel["difference"],
        "a": primary_panel["a"],
        "b": primary_panel["b"],
        "hit_counts": _hit_counts(
            systems["dense_1"]["replay"]["title"], systems["bm25_60"]["replay"]["title"]
        ),
    }
    secondary = {
        "name": "dense_1_minus_bm25_60",
        "metric": "hit_at_5",
        "mode": "replay",
        "form": "title_body",
        "difference": secondary_panel["difference"],
        "a": secondary_panel["a"],
        "b": secondary_panel["b"],
        "hit_counts": _hit_counts(
            systems["dense_1"]["replay"]["title_body"], systems["bm25_60"]["replay"]["title_body"]
        ),
    }

    primary_interval = primary["difference"].get("pooled", {}).get("interval", [0, 0])
    secondary_interval = secondary["difference"].get("pooled", {}).get("interval", [0, 0])
    primary_confirmed, secondary_confirmed = _confirmatory_flags(
        primary_interval, secondary_interval
    )
    primary["confirmed"] = primary_confirmed
    primary["confirmatory_status"] = (
        "primary superiority claim allowed" if primary_confirmed else "not confirmed"
    )
    secondary["confirmed"] = secondary_confirmed
    secondary["primary_gate_open"] = primary_confirmed
    secondary["confirmatory_status"] = (
        "secondary superiority claim allowed"
        if secondary_confirmed
        else "not confirmed (primary gate not met or interval does not exclude zero)"
    )

    wins_losses = {
        "primary": _wins_losses(
            systems["dense_1"]["replay"]["title"], systems["bm25_60"]["replay"]["title"]
        ),
        "secondary": _wins_losses(
            systems["dense_1"]["replay"]["title_body"],
            systems["bm25_60"]["replay"]["title_body"],
        ),
    }
    sensitivity = {
        "primary": _sensitivity(
            dataset,
            systems["dense_1"]["replay"]["title"],
            systems["bm25_60"]["replay"]["title"],
            "title",
        ),
        "secondary": _sensitivity(
            dataset,
            systems["dense_1"]["replay"]["title_body"],
            systems["bm25_60"]["replay"]["title_body"],
            "title_body",
        ),
    }

    dataset_sections = {
        "name": dataset.name,
        "corpus_time": dataset.extracted_at,
        "fingerprint_version": dataset.fingerprint_version,
        "fingerprints": {repo: value.fingerprint for repo, value in dataset.repositories.items()},
    }
    results: dict[str, Any] = {
        "schema": "issuesense-r6-results-v1",
        "protocol_sha256": protocol_sha256(),
        "repositories": sorted(dataset.repositories),
        "systems": list(SYSTEMS),
        "config": config,
        "dataset": dataset_sections,
        "counts": _counts(dataset, corpora),
        "metrics": metrics,
        "comparison_panels": panels,
        "primary": primary,
        "secondary": secondary,
        "wins_losses": wins_losses,
        "sensitivity": sensitivity,
        "lengths": _length_reports(dataset, corpora),
        "long_errors": _long_error_report(dataset, corpora, index_root, config),
        "exclusions": exclusion_summary(dataset),
        "history": {
            "rule": history_rule,
            "repositories": {
                repository: corpus.history_report for repository, corpus in sorted(corpora.items())
            },
            "impact": history_impact,
        },
        "limitations": [TRAINING_LIMIT],
    }
    rows = _outcome_rows(systems, dataset)
    return results, rows


def _write_outputs(
    output_dir: Path, results: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    results_text = json.dumps(results, indent=2, sort_keys=True) + "\n"
    rows_text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    with tempfile.NamedTemporaryFile("w", dir=output_dir, delete=False) as handle:
        handle.write(results_text)
        temp_results = Path(handle.name)
    with tempfile.NamedTemporaryFile("w", dir=output_dir, delete=False) as handle:
        handle.write(rows_text)
        temp_rows = Path(handle.name)
    os.replace(temp_rows, output_dir / "per-query.jsonl")
    os.replace(temp_results, output_dir / "results.json")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/r6/dataset.json"))
    parser.add_argument("--dataset-hash-record", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/r6"))
    parser.add_argument("--index-root", type=Path, default=INDEX_ROOT)
    parser.add_argument("--protocol-freeze", type=Path)
    parser.add_argument("--dataset-freeze", type=Path)
    parser.add_argument("--speed-json", type=Path)
    parser.add_argument("--history-rule", choices=("r6", "legacy"), default="r6")
    args = parser.parse_args(argv)
    dataset = load_frozen_dataset(args.dataset, hash_record=args.dataset_hash_record)
    require_r6_database(sorted(dataset.repositories))
    guard_for_scoring(args.dataset, args.protocol_freeze, args.dataset_freeze)
    if args.history_rule == "legacy" and not set(dataset.repositories) <= {
        "astral-sh/uv",
        "astral-sh/ruff",
    }:
        raise ValueError("the legacy history rule is only allowed for the uv/ruff rehearsal")
    results, rows = build_results(dataset, args.index_root, history_rule=args.history_rule)
    results["dataset_sha256"] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if args.speed_json is not None:
        speed = json.loads(args.speed_json.read_text(encoding="utf-8"))
        if speed.get("device") != "cpu":
            raise ValueError("R6 CPU speed report must use device=cpu")
        if speed.get("bm25_setting_index") != 60 or speed.get("final_dense_index") != 1:
            raise ValueError("R6 CPU speed report does not use the frozen final settings")
        if speed.get("query_count") != results["counts"]["query_forms"]["title"]:
            raise ValueError("R6 CPU speed report covers a different title query count")
        results["speed"] = {"device": "cpu", "source": "external_cpu_measurement", **speed}
    else:
        results["speed"] = {"status": "not_measured"}
    _write_outputs(args.output_dir, results, rows)
    decision = decide_from_results(results)
    print(f"results: {args.output_dir / 'results.json'}")
    print(f"per-query: {args.output_dir / 'per-query.jsonl'}")
    print(decision.text)
    return 0


if __name__ == "__main__":
    from issuesense.safe_output import run_safely

    raise SystemExit(run_safely(main))
