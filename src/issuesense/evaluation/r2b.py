"""R2b dense and hybrid evaluation primitives (after the frozen protocol)."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from issuesense.embeddings.index import DenseIndex
from issuesense.embeddings.texts import (
    creation_query_text,
    document_text,
    snapshot_document_text,
    state_at_inclusive,
    state_text,
    text_digest,
)
from issuesense.evaluation.bm25 import BM25Setting, SnapshotIndex, rank_scores
from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus
from issuesense.evaluation.dataset import DatasetQuery, EvaluationDataset
from issuesense.evaluation.metrics import QueryOutcome
from issuesense.evaluation.replay import ReplayState
from issuesense.evaluation.scoring import (
    query_text,
)
from issuesense.evaluation.tokenizer import cached_tokens


def _timeline(issue: IssueRecord) -> tuple[tuple[datetime, ...], tuple[str | None, ...]]:
    moments = tuple(
        sorted(
            {state.valid_from for state in issue.title_versions}
            | {state.valid_from for state in issue.body_versions}
        )
    )
    digests: list[str | None] = []
    for moment in moments:
        title_state, body_state = state_at_inclusive(issue, moment)
        text = document_text(state_text(title_state), state_text(body_state))
        digests.append(text_digest(text) if text else None)
    return moments, tuple(digests)


def _replay_digest(
    timeline: tuple[tuple[datetime, ...], tuple[str | None, ...]], moment: datetime
) -> str | None:
    moments, digests = timeline
    row = bisect_left(moments, moment) - 1
    return digests[row] if row >= 0 else None


@dataclass(frozen=True)
class DenseDocument:
    numbers: np.ndarray
    digests: tuple[str | None, ...]


def candidate_dense_documents(
    corpora: dict[str, RepositoryCorpus],
    dataset: EvaluationDataset,
) -> dict[tuple[str, int, str], DenseDocument]:
    """Candidate numbers + query-time document digests for both modes."""

    result: dict[tuple[str, int, str], DenseDocument] = {}
    for repository in sorted(dataset.repositories):
        corpus = corpora[repository]
        issues = corpus.issues
        numbers = np.asarray([issue.number for issue in issues], dtype=np.int64)
        created = np.asarray([issue.created_at for issue in issues], dtype=object)
        timelines = [_timeline(issue) for issue in issues]
        snapshot_digests = [
            text_digest(text) if (text := snapshot_document_text(issue)) else None
            for issue in issues
        ]
        for query in sorted(
            (item for item in dataset.queries if item.repository == repository),
            key=lambda item: item.number,
        ):
            quote = corpus.by_number[query.number]
            mask = np.asarray([created_at < quote.created_at for created_at in created], dtype=bool)
            positions = np.flatnonzero(mask)
            candidate_numbers = numbers[positions]
            snapshot = tuple(snapshot_digests[int(position)] for position in positions)
            replay = tuple(
                _replay_digest(timelines[int(position)], quote.created_at) for position in positions
            )
            result[(repository, query.number, "snapshot")] = DenseDocument(
                numbers=candidate_numbers, digests=snapshot
            )
            result[(repository, query.number, "replay")] = DenseDocument(
                numbers=candidate_numbers, digests=replay
            )
    return result


def _dense_outcome(
    query: DatasetQuery,
    numbers: np.ndarray,
    rounded: np.ndarray,
    index_key: str,
) -> tuple[QueryOutcome, tuple[int, ...]]:
    order = np.lexsort((numbers, -rounded))
    ranked = numbers[order]
    correct = set(query.earlier_cluster_members)
    first_correct = None
    for rank, number in enumerate(ranked.tolist(), start=1):
        if int(number) in correct:
            first_correct = rank
            break
    direct = None
    hits = np.flatnonzero(ranked == query.direct_target)
    if len(hits):
        direct = int(hits[0]) + 1
    outcome = QueryOutcome(
        repository=query.repository,
        issue_number=query.number,
        cluster_id=query.cluster_id,
        eligible_forms=query.eligible_forms,
        direct_target_earlier=query.direct_target_earlier,
        first_correct_rank=first_correct,
        direct_target_rank=direct,
        top10=tuple(int(number) for number in ranked[:10]),
        config_hash=index_key,
    )
    return outcome, tuple(int(number) for number in ranked[:100])


def dense_outcomes(
    corpora: dict[str, RepositoryCorpus],
    dataset: EvaluationDataset,
    indexes: Mapping[int, DenseIndex],
    documents: Mapping[tuple[str, int, str], DenseDocument] | None = None,
) -> tuple[
    dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    dict[tuple[int, str, str, str, int], tuple[int, ...]],
]:
    """Dense outcomes and top-100 numbers for every dense setting/mode/form."""

    documents = documents or candidate_dense_documents(corpora, dataset)
    outcomes: dict[tuple[int, str, str, str], list[QueryOutcome]] = defaultdict(list)
    tops: dict[tuple[int, str, str, str, int], tuple[int, ...]] = {}
    for dense_index, index in sorted(indexes.items()):
        rows = {digest: row for row, digest in enumerate(index.text_digests)}
        for mode in ("replay", "snapshot"):
            for form in ("title", "title_body"):
                for repository in sorted(dataset.repositories):
                    queries = sorted(
                        (
                            query
                            for query in dataset.queries
                            if query.repository == repository and form in query.eligible_forms
                        ),
                        key=lambda query: query.number,
                    )
                    for query in queries:
                        issue = corpora[repository].by_number[query.number]
                        text = creation_query_text(issue, form)
                        query_row = rows.get(text_digest(text))
                        docs = documents[(repository, query.number, mode)]
                        values: list[int] = []
                        numbers: list[int] = []
                        for number, digest in zip(docs.numbers.tolist(), docs.digests, strict=True):
                            if digest is None:
                                continue
                            row = rows.get(digest)
                            if row is None:
                                raise KeyError("required dense text has no stored vector")
                            values.append(row)
                            numbers.append(int(number))
                        if query_row is None or not values:
                            outcome = QueryOutcome(
                                repository=query.repository,
                                issue_number=query.number,
                                cluster_id=query.cluster_id,
                                eligible_forms=query.eligible_forms,
                                direct_target_earlier=query.direct_target_earlier,
                                first_correct_rank=None,
                                direct_target_rank=None,
                                top10=(),
                                config_hash=index.index_key,
                            )
                            top: tuple[int, ...] = ()
                        else:
                            candidate = index.vectors[values].astype(np.float64)
                            query_vector = index.vectors[query_row].astype(np.float64)
                            scores = candidate @ query_vector
                            rounded = np.round(scores, 6)
                            outcome, top = _dense_outcome(
                                query, np.asarray(numbers, dtype=np.int64), rounded, index.index_key
                            )
                        outcomes[(dense_index, mode, form, repository)].append(outcome)
                        tops[(dense_index, mode, form, repository, query.number)] = top
    result = {key: tuple(value) for key, value in outcomes.items()}
    return result, tops


def bm25_top_lists(
    corpora: dict[str, RepositoryCorpus],
    dataset: EvaluationDataset,
    setting: BM25Setting,
    *,
    limit: int = 100,
) -> dict[tuple[str, str, str, int], tuple[int, ...]]:
    """Full (top-100) BM25 lists required by RRF, for one setting."""

    result: dict[tuple[str, str, str, int], tuple[int, ...]] = {}
    for repository in sorted(dataset.repositories):
        corpus = corpora[repository]
        issues = corpus.issues
        issue_numbers = [issue.number for issue in issues]
        positions = {number: position for position, number in enumerate(issue_numbers)}
        snapshot = SnapshotIndex(
            numbers=issue_numbers,
            title_tokens=[
                cached_tokens(setting.tokenizer, issue.current_title) for issue in issues
            ],
            body_tokens=[
                cached_tokens(setting.tokenizer, issue.current_body or "") for issue in issues
            ],
            setting=setting,
        )
        for form in ("title", "title_body"):
            for mode in ("replay", "snapshot"):
                queries = sorted(
                    (
                        query
                        for query in dataset.queries
                        if query.repository == repository and form in query.eligible_forms
                    ),
                    key=lambda query: (
                        corpus.by_number[query.number].created_at
                        if mode == "replay"
                        else query.number
                    ),
                )
                state = ReplayState(corpus, setting) if mode == "replay" else None
                for query in queries:
                    issue = corpus.by_number[query.number]
                    terms = cached_tokens(setting.tokenizer, query_text(issue, form))
                    if state is not None:
                        state.advance_before(issue.created_at)
                        numbers, score_rows = state.scores_grid_dense(
                            terms, [(setting.k1, setting.b)]
                        )
                        ranked = rank_scores(numbers, score_rows[0], limit=limit)
                    else:
                        candidates = tuple(
                            candidate.number
                            for candidate in corpus.issues
                            if candidate.created_at < issue.created_at
                        )
                        all_scores = snapshot.score_array(terms)
                        candidate_scores = np.asarray(
                            [all_scores[positions[number]] for number in candidates],
                            dtype=np.float64,
                        )
                        ranked = rank_scores(
                            np.asarray(candidates, dtype=np.int64),
                            candidate_scores,
                            limit=limit,
                        )
                    result[(mode, form, repository, query.number)] = tuple(
                        int(number) for number, _score in ranked
                    )
    return result


def rrf_fuse(
    bm25_numbers: Sequence[int],
    dense_numbers: Sequence[int],
    *,
    k: int,
    depth: int,
) -> list[int]:
    """Reciprocal Rank Fusion on two already-ranked lists."""

    scores: dict[int, float] = {}
    for rank, number in enumerate(bm25_numbers[:depth], start=1):
        scores[int(number)] = scores.get(int(number), 0.0) + 1.0 / (k + rank)
    for rank, number in enumerate(dense_numbers[:depth], start=1):
        scores[int(number)] = scores.get(int(number), 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda number: (-scores[number], number))


@dataclass(frozen=True)
class HybridSetting:
    index: int
    dense_index: int
    k: int
    depth: int
    config_hash: str


def hybrid_settings(
    *, bm25_config_hash: str, dense_index_keys: Mapping[int, str]
) -> tuple[HybridSetting, ...]:
    settings: list[HybridSetting] = []
    index = 0
    for dense_index in sorted(dense_index_keys):
        for k in (20, 60):
            for depth in (50, 100):
                payload = {
                    "kind": "rrf",
                    "bm25_config_hash": bm25_config_hash,
                    "dense_index_key": dense_index_keys[dense_index],
                    "k": k,
                    "depth": depth,
                }
                digest = hashlib.sha256(
                    json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                settings.append(HybridSetting(index, dense_index, k, depth, digest))
                index += 1
    return tuple(settings)


def hybrid_outcomes(
    dataset: EvaluationDataset,
    bm25_lists: Mapping[tuple[str, str, str, int], tuple[int, ...]],
    dense_tops: Mapping[tuple[int, str, str, str, int], tuple[int, ...]],
    settings: Sequence[HybridSetting],
) -> dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]]:
    outcomes: dict[tuple[int, str, str, str], list[QueryOutcome]] = defaultdict(list)
    for setting in settings:
        for mode in ("replay", "snapshot"):
            for form in ("title", "title_body"):
                for repository in sorted(dataset.repositories):
                    queries = sorted(
                        (
                            query
                            for query in dataset.queries
                            if query.repository == repository and form in query.eligible_forms
                        ),
                        key=lambda query: query.number,
                    )
                    for query in queries:
                        bm25 = bm25_lists[(mode, form, repository, query.number)]
                        dense = dense_tops[
                            (setting.dense_index, mode, form, repository, query.number)
                        ]
                        fused = rrf_fuse(bm25, dense, k=setting.k, depth=setting.depth)
                        correct = set(query.earlier_cluster_members)
                        first = next(
                            (
                                rank
                                for rank, number in enumerate(fused, start=1)
                                if number in correct
                            ),
                            None,
                        )
                        direct = (
                            fused.index(query.direct_target) + 1
                            if query.direct_target in fused
                            else None
                        )
                        outcomes[(setting.index, mode, form, repository)].append(
                            QueryOutcome(
                                repository=query.repository,
                                issue_number=query.number,
                                cluster_id=query.cluster_id,
                                eligible_forms=query.eligible_forms,
                                direct_target_earlier=query.direct_target_earlier,
                                first_correct_rank=first,
                                direct_target_rank=direct,
                                top10=tuple(fused[:10]),
                                config_hash=setting.config_hash,
                            )
                        )
    return {key: tuple(value) for key, value in outcomes.items()}


def load_bm25_outcomes(
    path: Path,
    dataset: EvaluationDataset,
    indices: set[int],
) -> dict[tuple[int, str, str, str], tuple[QueryOutcome, ...]]:
    """Read frozen R2a1 per-query rows (no text) for selected settings."""

    queries = {(query.repository, query.number): query for query in dataset.queries}
    grouped: dict[tuple[int, str, str, str], list[QueryOutcome]] = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            index = int(row["setting_index"])
            if index not in indices:
                continue
            query = queries[(row["repository"], row["issue_number"])]
            grouped[(index, row["mode"], row["query_form"], row["repository"])].append(
                QueryOutcome(
                    repository=row["repository"],
                    issue_number=row["issue_number"],
                    cluster_id=query.cluster_id,
                    eligible_forms=tuple(row["eligible_forms"]),
                    direct_target_earlier=bool(row["direct_target_earlier"]),
                    first_correct_rank=row["first_correct_rank"],
                    direct_target_rank=row["direct_target_rank"],
                    top10=tuple(row["top10"]),
                    config_hash=row["config_hash"],
                )
            )
    return {
        key: tuple(sorted(values, key=lambda outcome: outcome.issue_number))
        for key, values in grouped.items()
    }


def metrics_by_setting(
    outcomes: Mapping[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
) -> dict[tuple[int, str, str, str], dict[str, int | float]]:
    from issuesense.evaluation.metrics import aggregate_metrics

    return {key: aggregate_metrics(value) for key, value in outcomes.items()}


def choose_setting_from_metric(
    candidates: Mapping[int, Mapping[str, float | int]],
) -> int:
    from issuesense.evaluation.selection import select_setting

    return select_setting(
        [
            (index, float(item["hit_at_5"]), float(item["mrr_at_10"]))
            for index, item in candidates.items()
        ]
    )


def cross_select(
    metrics_by_repository: Mapping[str, Mapping[int, Mapping[str, float | int]]],
) -> dict[str, int]:
    """Choose each target repository's setting using only the other repository."""

    repositories = sorted(metrics_by_repository)
    if len(repositories) != 2:
        raise ValueError("cross selection requires exactly two repositories")
    return {
        repository: choose_setting_from_metric(
            metrics_by_repository[next(other for other in repositories if other != repository)]
        )
        for repository in repositories
    }


def combined_outcomes(
    outcomes: Mapping[tuple[int, str, str, str], tuple[QueryOutcome, ...]],
    index: int,
    repositories: Sequence[str],
    *,
    mode: str = "replay",
    form: str = "title",
) -> tuple[QueryOutcome, ...]:
    return tuple(
        outcome
        for repository in repositories
        for outcome in outcomes[(index, mode, form, repository)]
    )
