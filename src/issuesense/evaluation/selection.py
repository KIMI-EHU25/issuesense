"""Selection rule and cross-scoring helpers for the BM25 evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def select_setting(scores: Sequence[tuple[int, float, float]]) -> int:
    """Pick (index, hit@5, mrr@10): higher hit, higher MRR, then lower index."""

    return min(scores, key=lambda score: (-score[1], -score[2], score[0]))[0]


def cross_scored_choices(chosen_by_repository: Mapping[str, int]) -> dict[str, int]:
    """For each repository, use the choice made from the other repository only."""

    if len(chosen_by_repository) != 2:
        raise ValueError("cross-scoring requires exactly two repositories")
    repositories = list(chosen_by_repository)
    return {
        repository: chosen_by_repository[
            next(other for other in repositories if other != repository)
        ]
        for repository in repositories
    }
