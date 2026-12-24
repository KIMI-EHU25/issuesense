"""Cluster bootstrap for paired evaluation comparisons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np

from issuesense.evaluation.metrics import QueryOutcome

BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20261224


@dataclass(frozen=True)
class BootstrapPlan:
    repository: str
    cluster_ids: tuple[int, ...]
    query_cluster_index: np.ndarray
    cluster_sizes: np.ndarray
    draws: np.ndarray

    def replicate_components(self, values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        if len(values) != len(self.query_cluster_index):
            raise ValueError("metric vector does not match the bootstrap outcomes")
        weights = np.asarray(values, dtype=float)
        cluster_sums = np.bincount(
            self.query_cluster_index,
            weights=weights,
            minlength=len(self.cluster_ids),
        )
        numerators = self.draws @ cluster_sums
        denominators = self.draws @ self.cluster_sizes
        return numerators, denominators

    def replicate_metric(self, values: Sequence[float]) -> np.ndarray:
        numerators, denominators = self.replicate_components(values)
        return cast(np.ndarray, numerators / denominators)


def build_bootstrap_plans(
    outcomes: Sequence[QueryOutcome],
    *,
    n_samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, BootstrapPlan]:
    """One shared draw plan per repository; values can change, draws do not."""

    rng = np.random.default_rng(seed)
    plans: dict[str, BootstrapPlan] = {}
    for repository in sorted({outcome.repository for outcome in outcomes}):
        selected = [outcome for outcome in outcomes if outcome.repository == repository]
        cluster_ids = sorted({outcome.cluster_id for outcome in selected})
        cluster_index = {cluster_id: index for index, cluster_id in enumerate(cluster_ids)}
        query_cluster_index = np.asarray(
            [cluster_index[outcome.cluster_id] for outcome in selected],
            dtype=np.int64,
        )
        cluster_sizes = np.bincount(query_cluster_index, minlength=len(cluster_ids)).astype(
            np.int64
        )
        draws = rng.multinomial(
            len(cluster_ids),
            np.full(len(cluster_ids), 1.0 / len(cluster_ids)),
            size=n_samples,
        )
        plans[repository] = BootstrapPlan(
            repository=repository,
            cluster_ids=tuple(cluster_ids),
            query_cluster_index=query_cluster_index,
            cluster_sizes=cluster_sizes,
            draws=draws,
        )
    return plans


def pooled_replicates(
    plans: Mapping[str, BootstrapPlan],
    values_by_repository: Mapping[str, Sequence[float]],
) -> np.ndarray:
    total_numerator: np.ndarray | None = None
    total_denominator: np.ndarray | None = None
    for repository, plan in plans.items():
        numerators, denominators = plan.replicate_components(values_by_repository[repository])
        total_numerator = numerators if total_numerator is None else total_numerator + numerators
        total_denominator = (
            denominators if total_denominator is None else total_denominator + denominators
        )
    if total_numerator is None or total_denominator is None:
        raise ValueError("at least one repository is required for pooled bootstrap")
    return cast(np.ndarray, total_numerator / total_denominator)


def interval(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(np.asarray(values, dtype=float), [2.5, 97.5])
    return float(low), float(high)
