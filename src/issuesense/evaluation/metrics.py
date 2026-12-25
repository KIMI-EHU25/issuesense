"""Rank-based retrieval metrics for the BM25 evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryOutcome:
    repository: str
    issue_number: int
    cluster_id: int
    eligible_forms: tuple[str, ...]
    direct_target_earlier: bool
    first_correct_rank: int | None
    direct_target_rank: int | None
    top10: tuple[int, ...]
    config_hash: str


def first_correct_rank(ranked_numbers: Sequence[int], correct: Iterable[int]) -> int | None:
    correct_set = set(correct)
    for rank, number in enumerate(ranked_numbers, start=1):
        if number in correct_set:
            return rank
    return None


def rank_of_number(ranked_numbers: Sequence[int], number: int) -> int | None:
    try:
        return ranked_numbers.index(number) + 1
    except ValueError:
        return None


def hit(outcome: QueryOutcome, k: int) -> bool:
    return outcome.first_correct_rank is not None and outcome.first_correct_rank <= k


def reciprocal_rank_at_10(outcome: QueryOutcome) -> float:
    rank = outcome.first_correct_rank
    if rank is None or rank > 10:
        return 0.0
    return 1.0 / rank


def direct_hit_at_5(outcome: QueryOutcome) -> bool:
    return (
        outcome.direct_target_earlier
        and outcome.direct_target_rank is not None
        and outcome.direct_target_rank <= 5
    )


def aggregate_metrics(outcomes: Sequence[QueryOutcome]) -> dict[str, int | float]:
    count = len(outcomes)
    if count == 0:
        return {
            "n": 0,
            "hit_at_1": 0.0,
            "hit_at_3": 0.0,
            "hit_at_5": 0.0,
            "hit_at_10": 0.0,
            "mrr_at_10": 0.0,
            "direct_eligible_n": 0,
            "direct_hit_at_5": 0.0,
        }
    return {
        "n": count,
        "hit_at_1": sum(hit(outcome, 1) for outcome in outcomes) / count,
        "hit_at_3": sum(hit(outcome, 3) for outcome in outcomes) / count,
        "hit_at_5": sum(hit(outcome, 5) for outcome in outcomes) / count,
        "hit_at_10": sum(hit(outcome, 10) for outcome in outcomes) / count,
        "mrr_at_10": sum(reciprocal_rank_at_10(outcome) for outcome in outcomes) / count,
        "direct_eligible_n": sum(outcome.direct_target_earlier for outcome in outcomes),
        "direct_hit_at_5": (
            sum(direct_hit_at_5(outcome) for outcome in outcomes)
            / sum(outcome.direct_target_earlier for outcome in outcomes)
            if any(outcome.direct_target_earlier for outcome in outcomes)
            else 0.0
        ),
    }
