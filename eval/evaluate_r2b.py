"""R2b dense/hybrid evaluation from stored vectors; deterministic numerical files."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import DenseIndex, dense_index_config, load_dense_index
from issuesense.embeddings.registry import DENSE_SETTINGS, MODEL_SPECS
from issuesense.embeddings.texts import all_r2b_texts
from issuesense.evaluation.bm25 import all_settings
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import EvaluationDataset, load_dataset
from issuesense.evaluation.metrics import QueryOutcome, aggregate_metrics
from issuesense.evaluation.r2b import (
    HybridSetting,
    bm25_top_lists,
    choose_setting_from_metric,
    dense_outcomes,
    hybrid_outcomes,
    hybrid_settings,
    load_bm25_outcomes,
)
from issuesense.evaluation.runner import _comparison_for_metric

INDEX_ROOT = Path("data/embeddings")
R2A1_RESULTS = Path("runs/r2a1/results.json")
R2A1_PER_QUERY = Path("runs/r2a1/per-query.jsonl")
FINAL_BM25 = 60
R0 = 0
METRICS = ("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10", "mrr_at_10", "direct_hit_at_5")
MODES = ("replay", "snapshot")
FORMS = ("title", "title_body")


def _comparison_panel(
    tuned: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]],
    baseline: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]],
) -> dict[str, Any]:
    panel: dict[str, Any] = {}
    for mode in MODES:
        panel[mode] = {}
        for form in FORMS:
            panel[mode][form] = {}
            for metric in METRICS:
                panel[mode][form][metric] = _comparison_for_metric(
                    tuned[(mode, form)],
                    baseline[(mode, form)],
                    metric,
                )
    return panel


def _outcome_source(
    outcomes: dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    index: int,
    mode: str,
    form: str,
    repositories: Sequence[str],
) -> dict[str, tuple[QueryOutcome, ...]]:
    return {repo: outcomes[(index, mode, form, repo)] for repo in repositories}


def _pooled_metrics(
    outcomes: dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    index: int,
    repositories: Sequence[str],
) -> dict[str, float]:
    values = tuple(
        value for repo in repositories for value in outcomes[(index, "replay", "title", repo)]
    )
    metrics = aggregate_metrics(values)
    return {key: float(metrics[key]) for key in ("hit_at_5", "mrr_at_10")}


def _choose_dense_on_repo(
    dense: dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    repositories: Sequence[str],
) -> dict[str, int]:
    result: dict[str, int] = {}
    for repo in repositories:
        candidates = {
            index: aggregate_metrics(dense[(index, "replay", "title", repo)])
            for index in (0, 1, 2, 3)
        }
        result[repo] = choose_setting_from_metric(candidates)
    return result


def _choose_dense_pooled(
    dense: dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    repositories: Sequence[str],
) -> int:
    candidates = {
        index: aggregate_metrics(
            tuple(
                value for repo in repositories for value in dense[(index, "replay", "title", repo)]
            )
        )
        for index in (0, 1, 2, 3)
    }
    return choose_setting_from_metric(candidates)


def _choose_hybrid(
    hybrid: dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    *,
    repo: str | None,
    repositories: Sequence[str],
    count: int,
) -> int:
    keys = range(count)
    candidates: dict[int, dict[str, int | float]] = {}
    for index in keys:
        if repo is None:
            values = tuple(
                value
                for target in repositories
                for value in hybrid[(index, "replay", "title", target)]
            )
        else:
            values = hybrid[(index, "replay", "title", repo)]
        candidates[index] = aggregate_metrics(values)
    return choose_setting_from_metric(candidates)


def _rrf_selection(
    setting: HybridSetting,
    bm25_indices: dict[str, int],
    dense_dense: dict[str, int],
) -> dict[str, object]:
    return {
        "setting_index": setting.index,
        "config_hash": setting.config_hash,
        "bm25_setting_index": bm25_indices,
        "dense_setting_index_on": dense_dense,
        "k": setting.k,
        "depth": setting.depth,
    }


def _panel_hit5_record(cell: dict[str, Any]) -> dict[str, Any]:
    return {
        "a": cell["a"],
        "b": cell["b"],
        "difference": cell["difference"],
    }


def _check_outcome_order(
    first: dict[str, tuple[QueryOutcome, ...]],
    second: dict[str, tuple[QueryOutcome, ...]],
) -> None:
    for repository, outcomes in first.items():
        if [item.issue_number for item in outcomes] != [
            item.issue_number for item in second[repository]
        ]:
            raise ValueError(f"outcome order mismatch for {repository}")


def _sensitivity_sets(
    dataset: EvaluationDataset,
) -> tuple[dict[str, int], set[tuple[str, int]], set[tuple[str, int]]]:
    counts: dict[tuple[str, int], int] = {}
    members: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for query in dataset.queries:
        key = (query.repository, query.cluster_id)
        counts[key] = counts.get(key, 0) + 1
        members.setdefault(key, []).append((query.repository, query.number))
    largest = min(counts, key=lambda key: (-counts[key], key))
    without = {
        (query.repository, query.number)
        for query in dataset.queries
        if (query.repository, query.cluster_id) != largest
    }
    first = {min(values) for values in members.values()}
    meta = {
        "largest_repository": largest[0],
        "largest_cluster_id": largest[1],
        "largest_cluster_queries": counts[largest],
        "first_query_per_cluster_count": len(first),
    }
    return meta, without, first


def _filter_map(
    values: dict[str, tuple[QueryOutcome, ...]], allowed: set[tuple[str, int]]
) -> dict[str, tuple[QueryOutcome, ...]]:
    return {
        repository: tuple(
            outcome for outcome in outcomes if (outcome.repository, outcome.issue_number) in allowed
        )
        for repository, outcomes in values.items()
    }


def _metric_summary(
    outcomes: dict[str, tuple[QueryOutcome, ...]],
) -> dict[str, Any]:
    """All reported metrics per repository, pooled, and equal-weight average."""

    per_repository = {repo: aggregate_metrics(values) for repo, values in outcomes.items()}
    pooled = aggregate_metrics(tuple(value for values in outcomes.values() for value in values))
    average = {
        metric: sum(float(per_repository[repo][metric]) for repo in sorted(outcomes))
        / len(outcomes)
        for metric in METRICS
    }
    return {
        "per_repository": per_repository,
        "pooled": pooled,
        "average": average,
    }


def _system_value(
    outcomes: dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    *,
    index: int,
    mode: str,
    form: str,
    repositories: Sequence[str],
) -> dict[str, tuple[QueryOutcome, ...]]:
    return {repo: outcomes[(index, mode, form, repo)] for repo in repositories}


def _reference_number(query: Any) -> int:
    if query.direct_target_earlier:
        return int(query.direct_target)
    return int(min(query.earlier_cluster_members))


def _reference_rank(outcome: QueryOutcome, reference: int) -> int | None:
    try:
        return outcome.top10.index(reference) + 1
    except ValueError:
        return None


def _rank_bin(rank: int | None) -> str:
    if rank == 1:
        return "1"
    if rank is not None and 2 <= rank <= 3:
        return "2-3"
    if rank is not None and 4 <= rank <= 5:
        return "4-5"
    if rank is not None and 6 <= rank <= 10:
        return "6-10"
    return "lower_or_none"


def _analysis_helpers(
    dataset: EvaluationDataset,
    dense: dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    dense_main: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]],
    hybrid_main: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]],
    cross_bm25: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]],
    repositories: Sequence[str],
    corpora: dict[str, Any],
) -> dict[str, Any]:
    meta, without, first = _sensitivity_sets(dataset)
    sensitivity: dict[str, Any] = {
        "largest_cluster": {
            "repository": meta["largest_repository"],
            "cluster_id": meta["largest_cluster_id"],
        },
        "largest_cluster_queries": meta["largest_cluster_queries"],
        "first_query_per_cluster_count": meta["first_query_per_cluster_count"],
    }
    for name, allowed in (
        ("without_largest_cluster", without),
        ("first_query_of_each_cluster", first),
    ):
        block: dict[str, Any] = {
            "n": len(allowed),
            "counts": {
                "pooled": len(allowed),
                "per_repository": {
                    repo: sum(
                        1
                        for query in dataset.queries
                        if query.repository == repo and (query.repository, query.number) in allowed
                    )
                    for repo in repositories
                },
            },
        }
        for system in ("dense", "hybrid"):
            tuned = dense_main if system == "dense" else hybrid_main
            block[system] = _comparison_for_metric(
                _filter_map(tuned[("replay", "title")], allowed),
                _filter_map(cross_bm25[("replay", "title")], allowed),
                "hit_at_5",
            )
        sensitivity[name] = block

    queries = [(query.repository, query.number) for query in dataset.queries]
    baseline = {
        (o.repository, o.issue_number): o
        for repo in repositories
        for o in cross_bm25[("replay", "title")][repo]
    }
    dense_cross = {
        (o.repository, o.issue_number): o
        for repo in repositories
        for o in dense_main[("replay", "title")][repo]
    }
    hybrid_cross = {
        (o.repository, o.issue_number): o
        for repo in repositories
        for o in hybrid_main[("replay", "title")][repo]
    }
    pattern: dict[str, Any] = {}
    for mask, names in (
        (0, "none"),
        (1, "only_bm25"),
        (2, "only_dense"),
        (3, "bm25_dense"),
        (4, "only_hybrid"),
        (5, "bm25_hybrid"),
        (6, "dense_hybrid"),
        (7, "all_three"),
    ):
        keys = [
            {"repository": repo, "number": number}
            for repo, number in sorted(queries)
            if (
                int((baseline[(repo, number)].first_correct_rank or 99) <= 5)
                | (int((dense_cross[(repo, number)].first_correct_rank or 99) <= 5) << 1)
                | (int((hybrid_cross[(repo, number)].first_correct_rank or 99) <= 5) << 2)
            )
            == mask
        ]
        pattern[names] = {"count": len(keys), "issues": keys}

    transitions: dict[str, Any] = {}
    for system, values in (("dense", dense_cross), ("hybrid", hybrid_cross)):
        table: dict[str, dict[str, int]] = {}
        for repo, number in queries:
            old = _rank_bin(baseline[(repo, number)].first_correct_rank)
            new = _rank_bin(values[(repo, number)].first_correct_rank)
            table.setdefault(old, {})
            table[old][new] = table[old].get(new, 0) + 1
        transitions[system] = table

    # Reference-answer length: full token count of the chosen answer's document
    # text at the strict Replay time, including special tokens.
    from transformers import AutoTokenizer

    from issuesense.embeddings.registry import get_models_dir
    from issuesense.embeddings.texts import document_text_at

    reference_texts: dict[tuple[str, int], str] = {}
    reference_numbers: dict[tuple[str, int], int] = {}
    for query in dataset.queries:
        issue = corpora[query.repository].by_number[query.number]
        reference = _reference_number(query)
        reference_numbers[(query.repository, query.number)] = reference
        reference_texts[(query.repository, query.number)] = document_text_at(
            corpora[query.repository].by_number[reference], issue.created_at
        )
    length_by_model: dict[str, dict[tuple[str, int], int]] = {}
    for spec in MODEL_SPECS.values():
        tokenizer = AutoTokenizer.from_pretrained(
            str(get_models_dir() / spec.folder),
            local_files_only=True,
            trust_remote_code=False,
        )
        keys = list(reference_texts)
        values = [reference_texts[key] for key in keys]
        lengths: list[int] = []
        for start in range(0, len(values), 32):
            encoded = tokenizer(
                values[start : start + 32],
                truncation=False,
                padding=False,
                verbose=False,
            )
            lengths.extend(len(ids) for ids in encoded["input_ids"])
        mapping = dict(zip(keys, lengths, strict=True))
        length_by_model[spec.key] = mapping

    system_outcomes: dict[str, dict[tuple[str, int], QueryOutcome]] = {
        "bm25": baseline,
        "dense_0": {
            (o.repository, o.issue_number): o
            for repo in repositories
            for o in dense[(0, "replay", "title", repo)]
        },
        "dense_1": {
            (o.repository, o.issue_number): o
            for repo in repositories
            for o in dense[(1, "replay", "title", repo)]
        },
        "dense_2": {
            (o.repository, o.issue_number): o
            for repo in repositories
            for o in dense[(2, "replay", "title", repo)]
        },
        "dense_3": {
            (o.repository, o.issue_number): o
            for repo in repositories
            for o in dense[(3, "replay", "title", repo)]
        },
        "hybrid": hybrid_cross,
    }
    by_group: dict[str, Any] = {}
    for model_key, mapping in length_by_model.items():
        group_data: dict[str, Any] = {}
        for group in ("le_512", "513_2048", "gt_2048"):
            keys = [
                key
                for key in queries
                if (mapping[key] <= 512 and group == "le_512")
                or (512 < mapping[key] <= 2048 and group == "513_2048")
                or (mapping[key] > 2048 and group == "gt_2048")
            ]
            bands: dict[str, Any] = {"queries": len(keys), "systems": {}}
            for system, values in system_outcomes.items():
                ranks = [_reference_rank(values[key], reference_numbers[key]) for key in keys]
                hits5 = sum(rank is not None and rank <= 5 for rank in ranks)
                mrr = sum(1.0 / rank if rank is not None and rank <= 10 else 0.0 for rank in ranks)
                bands["systems"][system] = {
                    "n": len(keys),
                    "reference_hit_at_5_count": hits5,
                    "reference_hit_at_5_rate": hits5 / len(keys) if keys else 0.0,
                    "reference_mrr_at_10": mrr / len(keys) if keys else 0.0,
                }
            group_data[group] = bands
        budget_compare: dict[str, Any] = {}
        for budget_group, low, high in (
            ("513_2048", 0 if model_key == "granite" else 2, 1 if model_key == "granite" else 3),
            ("gt_2048", 0 if model_key == "granite" else 2, 1 if model_key == "granite" else 3),
        ):
            keys = [
                key
                for key in queries
                if (512 < mapping[key] <= 2048 and budget_group == "513_2048")
                or (mapping[key] > 2048 and budget_group == "gt_2048")
            ]
            lower_hits = {
                key
                for key in keys
                if (
                    _reference_rank(system_outcomes[f"dense_{low}"][key], reference_numbers[key])
                    or 99
                )
                <= 5
            }
            higher_hits = {
                key
                for key in keys
                if (
                    _reference_rank(system_outcomes[f"dense_{high}"][key], reference_numbers[key])
                    or 99
                )
                <= 5
            }
            budget_compare[budget_group] = {
                "n": len(keys),
                "won_by_2048": len(higher_hits - lower_hits),
                "lost_by_2048": len(lower_hits - higher_hits),
                "won_issues": [
                    {"repository": k[0], "number": k[1]} for k in sorted(higher_hits - lower_hits)
                ],
                "lost_issues": [
                    {"repository": k[0], "number": k[1]} for k in sorted(lower_hits - higher_hits)
                ],
            }
        by_group[model_key] = {**group_data, "budget_compare": budget_compare}

    return {
        "sensitivity": sensitivity,
        "queries_by_outcome": pattern,
        "rank_transitions": transitions,
        "answer_length": by_group,
    }


def main(output: Path = Path("runs/r2b"), *, write_final_settings: bool = True) -> int:
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    engine = make_engine(load_settings().evaluation_database_url)
    repositories = sorted(dataset.repositories)
    corpora = {repo: load_corpus(engine, repo) for repo in repositories}
    engine.dispose()
    texts = all_r2b_texts(dataset, corpora)
    if len(texts) != 33424:
        raise RuntimeError(f"unexpected dense text count {len(texts)}")

    indexes: dict[int, DenseIndex] = {}
    for setting in DENSE_SETTINGS:
        config = dense_index_config(setting, MODEL_SPECS[setting.model])
        indexes[setting.index] = load_dense_index(INDEX_ROOT, config)
    dense, dense_tops = dense_outcomes(corpora, dataset, indexes)

    r2a1 = json.loads(R2A1_RESULTS.read_text())
    chosen_bm25 = {
        repo: int(r2a1["selection"]["chosen_on"][repo]["setting_index"]) for repo in repositories
    }
    if chosen_bm25 != {repo: FINAL_BM25 for repo in repositories}:
        raise RuntimeError("R2a1 BM25 choices differ from the frozen final setting")
    bm25_settings = all_settings(("A", "B2"))
    bm25_outcomes = load_bm25_outcomes(
        R2A1_PER_QUERY, dataset, {R0, FINAL_BM25, *chosen_bm25.values()}
    )

    # The cross-scored BM25 baseline is the setting chosen on the other repo.
    cross_bm25: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]] = {}
    for mode in MODES:
        for form in FORMS:
            cross_bm25[(mode, form)] = {
                repo: bm25_outcomes[
                    (
                        chosen_bm25[next(other for other in repositories if other != repo)],
                        mode,
                        form,
                        repo,
                    )
                ]
                for repo in repositories
            }

    chosen_dense_on = _choose_dense_on_repo(dense, repositories)
    chosen_dense_cross = {
        repo: chosen_dense_on[next(other for other in repositories if other != repo)]
        for repo in repositories
    }
    dense_main: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]] = {}
    for mode in MODES:
        for form in FORMS:
            dense_main[(mode, form)] = {
                repo: dense[(chosen_dense_cross[repo], mode, form, repo)] for repo in repositories
            }
    dense_panel = _comparison_panel(dense_main, cross_bm25)

    # RRF uses the BM25 setting chosen on the same repository as the choice.
    hybrid_by_bm25: dict[int, dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]]] = {}
    hybrid_defs_by_bm25: dict[int, tuple[HybridSetting, ...]] = {}
    dense_keys = {index: value.index_key for index, value in indexes.items()}
    for bm25_index in sorted(set(chosen_bm25.values()) | {FINAL_BM25}):
        setting = bm25_settings[bm25_index]
        setting_key = r2a1["settings"][bm25_index]["config_hash"]
        definitions = hybrid_settings(
            bm25_config_hash=str(setting_key), dense_index_keys=dense_keys
        )
        lists = bm25_top_lists(corpora, dataset, setting, limit=100)
        hybrid_by_bm25[bm25_index] = hybrid_outcomes(dataset, lists, dense_tops, definitions)
        hybrid_defs_by_bm25[bm25_index] = definitions

    chosen_hybrid_on: dict[str, int] = {}
    for repo in repositories:
        chosen_hybrid_on[repo] = _choose_hybrid(
            hybrid_by_bm25[chosen_bm25[repo]], repo=repo, repositories=repositories, count=16
        )
    chosen_hybrid_cross = {
        repo: chosen_hybrid_on[next(other for other in repositories if other != repo)]
        for repo in repositories
    }
    hybrid_main: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]] = {}
    for mode in MODES:
        for form in FORMS:
            hybrid_main[(mode, form)] = {}
            for repo in repositories:
                other = next(other for other in repositories if other != repo)
                hybrid_main[(mode, form)][repo] = hybrid_by_bm25[chosen_bm25[other]][
                    (chosen_hybrid_cross[repo], mode, form, repo)
                ]
    hybrid_panel = _comparison_panel(hybrid_main, cross_bm25)

    # Final settings: dense chosen on both repositories pooled; hybrid chosen
    # on both with final BM25 fixed at 60; final BM25 is the R2a1 frozen 60.
    final_dense_index = _choose_dense_pooled(dense, repositories)
    final_hybrid_index = _choose_hybrid(
        hybrid_by_bm25[FINAL_BM25], repo=None, repositories=repositories, count=16
    )
    hybrid_defs_final = hybrid_defs_by_bm25[FINAL_BM25]

    # Fixed k=60/depth=100 hybrid: only dense is chosen on the other repo, with
    # the BM25 setting chosen there. Also the 4-setting descriptive table.
    fixed_choice_on: dict[str, int] = {}
    fixed_dense_by_repo: dict[str, int] = {}
    for repo in repositories:
        hyb = hybrid_by_bm25[chosen_bm25[repo]]
        dense_candidates = {}
        for item in hybrid_defs_by_bm25[chosen_bm25[repo]]:
            if item.k == 60 and item.depth == 100:
                dense_candidates[item.dense_index] = aggregate_metrics(
                    hyb[(item.index, "replay", "title", repo)]
                )
        best_dense = choose_setting_from_metric(dense_candidates)
        fixed_dense_by_repo[repo] = best_dense
        item = next(
            setting
            for setting in hybrid_defs_by_bm25[chosen_bm25[repo]]
            if setting.dense_index == best_dense and setting.k == 60 and setting.depth == 100
        )
        fixed_choice_on[repo] = item.index

    fixed_main: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]] = {}
    for mode in MODES:
        for form in FORMS:
            fixed_main[(mode, form)] = {}
            for repo in repositories:
                other = next(other for other in repositories if other != repo)
                index = fixed_choice_on[other]
                fixed_main[(mode, form)][repo] = hybrid_by_bm25[chosen_bm25[other]][
                    (index, mode, form, repo)
                ]

    final_dense_maps: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]] = {}
    final_hybrid_maps: dict[tuple[str, str], dict[str, tuple[QueryOutcome, ...]]] = {}
    for mode in MODES:
        for form in FORMS:
            final_dense_maps[(mode, form)] = {
                repo: dense[(final_dense_index, mode, form, repo)] for repo in repositories
            }
            final_hybrid_maps[(mode, form)] = {
                repo: hybrid_by_bm25[FINAL_BM25][(final_hybrid_index, mode, form, repo)]
                for repo in repositories
            }
    bm25_60_maps = {
        (mode, form): {repo: bm25_outcomes[(FINAL_BM25, mode, form, repo)] for repo in repositories}
        for mode in MODES
        for form in FORMS
    }
    bm25_r0_maps = {
        (mode, form): {repo: bm25_outcomes[(R0, mode, form, repo)] for repo in repositories}
        for mode in MODES
        for form in FORMS
    }
    fixed_vs_cross = _comparison_panel(fixed_main, cross_bm25)
    fixed_vs_60 = _comparison_panel(fixed_main, bm25_60_maps)
    fixed_vs_r0 = _comparison_panel(fixed_main, bm25_r0_maps)
    final_vs_60_dense = _comparison_panel(final_dense_maps, bm25_60_maps)
    final_vs_r0_dense = _comparison_panel(final_dense_maps, bm25_r0_maps)
    final_vs_60_hybrid = _comparison_panel(final_hybrid_maps, bm25_60_maps)
    final_vs_r0_hybrid = _comparison_panel(final_hybrid_maps, bm25_r0_maps)
    analyses = _analysis_helpers(
        dataset,
        dense,
        dense_main,
        hybrid_main,
        cross_bm25,
        repositories,
        corpora,
    )
    aggregate_scopes: dict[str, Any] = {
        "dense": {
            str(setting): {
                mode: {
                    form: _metric_summary(
                        {repo: dense[(setting, mode, form, repo)] for repo in repositories}
                    )
                    for form in FORMS
                }
                for mode in MODES
            }
            for setting in range(4)
        },
        "hybrid": {
            str(setting): {
                mode: {
                    form: _metric_summary(
                        {
                            repo: hybrid_by_bm25[chosen_bm25[repo]][(setting, mode, form, repo)]
                            for repo in repositories
                        }
                    )
                    for form in FORMS
                }
                for mode in MODES
            }
            for setting in range(16)
        },
    }
    descriptive_k60_d100 = []
    for dense_index in range(4):
        selected = next(
            item
            for item in hybrid_defs_final
            if item.dense_index == dense_index and item.k == 60 and item.depth == 100
        )
        descriptive_k60_d100.append(
            {
                "dense_setting_index": dense_index,
                "hybrid_setting_index": selected.index,
                "k": 60,
                "depth": 100,
                "replay_title": _metric_summary(
                    {
                        repo: hybrid_by_bm25[chosen_bm25[repo]][
                            (selected.index, "replay", "title", repo)
                        ]
                        for repo in repositories
                    }
                ),
            }
        )

    result: dict[str, Any] = {
        "protocol_sha256": hashlib.sha256(Path("eval/protocol-r2b.md").read_bytes()).hexdigest(),
        "dataset": dataset.name,
        "dense_settings": [
            {
                "index": setting.index,
                "model": setting.model,
                "budget": setting.budget,
                "dimensions": setting.model_spec.dimensions,
                "index_key": indexes[setting.index].index_key,
                "config": indexes[setting.index].config,
            }
            for setting in DENSE_SETTINGS
        ],
        "bm25_settings": [
            {"index": index, "config_hash": setting.config_hash, **setting.as_dict()}
            for index, setting in enumerate(bm25_settings)
        ],
        "dense_outcomes": dense,
        "dense_main": dense_main,
        "cross_bm25": cross_bm25,
        "hybrid_main": hybrid_main,
        "fixed_main": fixed_main,
        "chosen_bm25_on": chosen_bm25,
        "chosen_dense_on": chosen_dense_on,
        "chosen_dense_cross": chosen_dense_cross,
        "chosen_hybrid_on": chosen_hybrid_on,
        "chosen_hybrid_cross": chosen_hybrid_cross,
        "final_bm25_setting_index": FINAL_BM25,
        "final_dense_setting_index": final_dense_index,
        "final_hybrid_setting_index": final_hybrid_index,
        "final_hybrid": {
            **hybrid_defs_final[final_hybrid_index].__dict__,
            "bm25_setting_index": FINAL_BM25,
        },
        "fixed_hybrid": {
            "k": 60,
            "depth": 100,
            "dense_setting_on": fixed_dense_by_repo,
            "selected_hybrid_index_on": fixed_choice_on,
        },
        "hybrid_settings": [
            {
                "index": item.index,
                "dense_index": item.dense_index,
                "k": item.k,
                "depth": item.depth,
                "config_hash": item.config_hash,
                "bm25_setting_index": FINAL_BM25,
            }
            for item in hybrid_defs_final
        ],
        "dense_main_panel": dense_panel,
        "hybrid_main_panel": hybrid_panel,
        "fixed_hybrid_vs_cross_bm25": fixed_vs_cross,
        "fixed_hybrid_vs_bm25_60": fixed_vs_60,
        "fixed_hybrid_vs_r0": fixed_vs_r0,
        "final_dense_vs_bm25_60": final_vs_60_dense,
        "final_dense_vs_r0": final_vs_r0_dense,
        "final_hybrid_vs_bm25_60": final_vs_60_hybrid,
        "final_hybrid_vs_r0": final_vs_r0_hybrid,
        "analyses": analyses,
        "aggregate_scopes": aggregate_scopes,
        "fixed_hybrid_k60_depth100_descriptive": descriptive_k60_d100,
        "aggregates": {
            "dense": {
                str(setting): {
                    mode: {
                        form: {
                            repo: aggregate_metrics(dense[(setting, mode, form, repo)])
                            for repo in repositories
                        }
                        for form in FORMS
                    }
                    for mode in MODES
                }
                for setting in range(4)
            },
            "hybrid": {
                str(setting): {
                    mode: {
                        form: {
                            repo: aggregate_metrics(
                                hybrid_by_bm25[chosen_bm25[repo]][(setting, mode, form, repo)]
                            )
                            for repo in repositories
                        }
                        for form in FORMS
                    }
                    for mode in MODES
                }
                for setting in range(16)
            },
        },
    }
    # The full per-query rows are written separately (stable tuple order).
    rows: list[dict[str, object]] = []
    for setting in range(4):
        for mode in MODES:
            for form in FORMS:
                for repo in repositories:
                    for outcome in dense[(setting, mode, form, repo)]:
                        rows.append(
                            {
                                "system": "dense",
                                "setting_index": setting,
                                "mode": mode,
                                "query_form": form,
                                "repository": repo,
                                "issue_number": outcome.issue_number,
                                "eligible_forms": list(outcome.eligible_forms),
                                "first_correct_rank": outcome.first_correct_rank,
                                "top10": list(outcome.top10),
                                "direct_target_rank": outcome.direct_target_rank,
                                "direct_target_earlier": outcome.direct_target_earlier,
                                "config_hash": outcome.config_hash,
                            }
                        )
    for setting in range(16):
        for mode in MODES:
            for form in FORMS:
                for repo in repositories:
                    for outcome in hybrid_by_bm25[chosen_bm25[repo]][(setting, mode, form, repo)]:
                        rows.append(
                            {
                                "system": "hybrid",
                                "setting_index": setting,
                                "mode": mode,
                                "query_form": form,
                                "repository": repo,
                                "issue_number": outcome.issue_number,
                                "eligible_forms": list(outcome.eligible_forms),
                                "first_correct_rank": outcome.first_correct_rank,
                                "top10": list(outcome.top10),
                                "direct_target_rank": outcome.direct_target_rank,
                                "direct_target_earlier": outcome.direct_target_earlier,
                                "config_hash": outcome.config_hash,
                            }
                        )

    # Dump deterministic files.  Objects with tuple keys are converted through
    # plain list-keyed representations below.
    output.mkdir(parents=True, exist_ok=True)
    final_settings_payload = {
        "bm25": json.loads(Path("eval/final-setting-r2a1.json").read_text()),
        "dense": {
            "setting_index": final_dense_index,
            "index_key": indexes[final_dense_index].index_key,
        },
        "hybrid": {
            **hybrid_defs_final[final_hybrid_index].__dict__,
            "bm25_setting_index": FINAL_BM25,
        },
    }
    if write_final_settings:
        Path("eval/final-settings-r2b.json").write_text(
            json.dumps(final_settings_payload, indent=2, sort_keys=True) + "\n"
        )
    (output / "results.json").write_text(
        json.dumps(_jsonable(result), indent=2, sort_keys=True) + "\n"
    )
    with (output / "per-query.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    print("wrote", output / "results.json", len(rows), "per-query rows")
    return 0


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            json.dumps(key, sort_keys=True, separators=(",", ":"))
            if not isinstance(key, str)
            else key: _jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "__dict__"):
        return _jsonable(value.__dict__)
    raise TypeError(f"cannot serialize {type(value)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/r2b"))
    parser.add_argument(
        "--write-final-settings", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    raise SystemExit(main(output=args.output_dir, write_final_settings=args.write_final_settings))
