from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from issuesense.evaluation.bm25 import (
    BM25Setting,
    SnapshotIndex,
    all_settings,
    rank_score_map,
    rank_scores,
)
from issuesense.evaluation.bootstrap import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    BootstrapPlan,
    build_bootstrap_plans,
    pooled_replicates,
)
from issuesense.evaluation.corpus import IssueRecord, RepositoryCorpus, TextState
from issuesense.evaluation.dataset import DatasetQuery, EvaluationDataset
from issuesense.evaluation.metrics import (
    QueryOutcome,
    aggregate_metrics,
    first_correct_rank,
)
from issuesense.evaluation.replay import ReplayState
from issuesense.evaluation.runner import _selection
from issuesense.evaluation.scoring import replay_outcomes, snapshot_outcomes
from issuesense.evaluation.selection import cross_scored_choices, select_setting
from issuesense.evaluation.tokenizer import cached_tokens, tokenizer

T0 = datetime(2024, 1, 1, tzinfo=UTC)
T1 = T0 + timedelta(days=1)
T2 = T0 + timedelta(days=2)
T3 = T0 + timedelta(days=3)
T4 = T0 + timedelta(days=4)
T5 = T0 + timedelta(days=5)

SETTING = BM25Setting(
    tokenizer="A",
    index_mode="title_body",
    title_weight=2,
    k1=1.2,
    b=0.75,
)


def _states(points: tuple[tuple[datetime, str | None], ...]) -> tuple[TextState, ...]:
    return tuple(
        TextState(valid_from=at, sequence=index, text=text, is_gap=text is None)
        for index, (at, text) in enumerate(points)
    )


def _issue(
    number: int,
    created: datetime,
    title: str,
    body: str = "",
    *,
    title_versions: tuple[tuple[datetime, str | None], ...] | None = None,
    body_versions: tuple[tuple[datetime, str | None], ...] | None = None,
    current_title: str | None = None,
    current_body: str | None = None,
) -> IssueRecord:
    if title_versions is None:
        title_versions = ((created, title),)
    if body_versions is None:
        body_versions = ((created, body),)
    return IssueRecord(
        number=number,
        created_at=created,
        current_title=title if current_title is None else current_title,
        current_body=body if current_body is None else current_body,
        title_versions=_states(title_versions),
        body_versions=_states(body_versions),
    )


def _corpus(*issues: IssueRecord) -> RepositoryCorpus:
    return RepositoryCorpus(slug="org/repo", issues=tuple(sorted(issues, key=lambda i: i.number)))


def _query(
    number: int,
    earlier: tuple[int, ...],
    direct: int,
    *,
    cluster: int = 1,
    forms: tuple[str, ...] = ("title", "title_body"),
    direct_earlier: bool = True,
) -> DatasetQuery:
    return DatasetQuery(
        repository="org/repo",
        number=number,
        cluster_id=cluster,
        earlier_cluster_members=earlier,
        direct_target=direct,
        direct_target_earlier=direct_earlier,
        eligible_forms=forms,
    )


def _outcome(
    rank: int | None,
    *,
    repository: str = "org/repo",
    number: int = 1,
    cluster: int = 1,
    direct_rank: int | None = None,
    direct_earlier: bool = False,
) -> QueryOutcome:
    return QueryOutcome(
        repository=repository,
        issue_number=number,
        cluster_id=cluster,
        eligible_forms=("title",),
        direct_target_earlier=direct_earlier,
        first_correct_rank=rank,
        direct_target_rank=direct_rank,
        top10=(),
        config_hash="config",
    )


def test_query_issue_is_never_a_candidate() -> None:
    corpus = _corpus(
        _issue(1, T0, "red"),
        _issue(2, T1, "red"),
    )
    query = _query(2, (1,), 1)
    state = ReplayState(corpus, SETTING)
    state.advance_before(T1)
    assert not state.contains(2)
    replay = replay_outcomes(corpus, [query], SETTING, "title")[0]
    snapshot = snapshot_outcomes(corpus, [query], SETTING, "title")[0]
    assert 2 not in replay.top10
    assert 2 not in snapshot.top10


def test_later_issues_are_never_candidates() -> None:
    corpus = _corpus(
        _issue(1, T0, "red"),
        _issue(2, T1, "red"),
        _issue(3, T2, "red"),
    )
    query = _query(2, (1,), 1)
    state = ReplayState(corpus, SETTING)
    state.advance_before(T1)
    assert not state.contains(3)
    assert state.document_count == 1
    replay = replay_outcomes(corpus, [query], SETTING, "title")[0]
    snapshot = snapshot_outcomes(corpus, [query], SETTING, "title")[0]
    assert 3 not in replay.top10
    assert 3 not in snapshot.top10


def test_same_creation_time_is_never_a_candidate() -> None:
    corpus = _corpus(
        _issue(1, T0, "red"),
        _issue(2, T1, "red"),
        _issue(3, T1, "sameonly"),
    )
    query = _query(2, (1,), 1)
    state = ReplayState(corpus, SETTING)
    state.advance_before(T1)
    assert not state.contains(3)
    assert state.document_count == 1
    assert replay_outcomes(corpus, [query], SETTING, "title")[0].top10 == (1,)
    snapshot = snapshot_outcomes(corpus, [query], SETTING, "title")[0]
    assert 3 not in snapshot.top10


def test_later_title_and_body_edits_are_not_visible_in_replay() -> None:
    corpus = _corpus(
        _issue(
            1,
            T0,
            "oldword",
            "oldbody",
            title_versions=((T0, "oldword"), (T4, "newword")),
            body_versions=((T0, "oldbody"), (T4, "newbody")),
            current_title="newword",
            current_body="newbody",
        ),
        _issue(2, T3, "oldword"),
    )
    state = ReplayState(corpus, SETTING)
    state.advance_before(T3)
    assert state.document_frequency("newword") == 0
    assert state.document_frequency("newbody") == 0
    assert state.document_frequency("oldword") > 0
    with pytest.raises(ValueError, match="cannot move backwards"):
        state.advance_before(T2)


def _stats_corpus() -> RepositoryCorpus:
    return _corpus(
        _issue(1, T0, "red red", "blue"),
        _issue(2, T1, "red green", "green delta"),
        _issue(3, T2, "red"),
    )


def test_document_count_uses_only_documents_existing_at_query_time() -> None:
    state = ReplayState(_stats_corpus(), SETTING)
    state.advance_before(T2)
    assert state.document_count == 2
    assert not state.contains(3)


def test_document_frequency_uses_only_documents_at_query_time() -> None:
    state = ReplayState(_stats_corpus(), SETTING)
    state.advance_before(T2)
    assert state.document_frequency("red") == 2
    assert state.document_frequency("green") == 1
    assert state.document_frequency("delta") == 1


def test_average_length_is_weighted_and_time_scoped() -> None:
    state = ReplayState(_stats_corpus(), SETTING)
    state.advance_before(T2)
    # w=2: doc 1 has 4 red + 1 blue; doc 2 has 2 red + 3 green + 1 delta.
    assert state.total_length == 11
    assert state.average_length == pytest.approx(5.5)


def test_later_issues_and_edits_do_not_change_an_earlier_replay_result() -> None:
    corpus = _corpus(_issue(1, T0, "red"), _issue(2, T3, "red"))
    state = ReplayState(corpus, SETTING)
    state.advance_before(T3)
    before = state.ranked(("red",))

    later_corpus = _corpus(
        _issue(
            1,
            T0,
            "red",
            title_versions=((T0, "red"), (T4, "red red red red")),
            current_title="red red red red",
        ),
        _issue(2, T3, "red"),
        _issue(3, T4, "red red red"),
    )
    later_state = ReplayState(later_corpus, SETTING)
    later_state.advance_before(T3)
    assert later_state.ranked(("red",)) == before


def test_gap_version_is_empty_and_never_uses_later_text() -> None:
    issue = _issue(
        1,
        T0,
        "oldterm",
        "",
        title_versions=((T0, "oldterm"), (T1, None), (T3, "laterterm")),
        current_title="laterterm",
    )
    corpus = _corpus(issue, _issue(2, T2, "unrelated"))
    setting = BM25Setting("A", "title_only", None, 1.2, 0.75)
    state = ReplayState(corpus, setting)
    state.advance_before(T2)
    assert corpus.by_number[1].text_before("title", T2) == ""
    assert state.document_length(1) == 0
    assert state.document_frequency("oldterm") == 0
    assert state.document_frequency("laterterm") == 0
    state.advance_before(T3)
    assert state.document_frequency("laterterm") == 0
    state.advance_before(T3 + timedelta(seconds=1))
    assert state.document_frequency("laterterm") == 1


def test_several_correct_answers_use_the_best_rank() -> None:
    assert first_correct_rank([9, 2, 7, 1], {1, 7}) == 3
    assert first_correct_rank([9, 2, 7, 1], {1, 2}) == 2
    assert first_correct_rank([9, 2, 7, 1], {5}) is None


def test_direct_target_metric_differs_from_cluster_metric() -> None:
    outcome = _outcome(1, direct_rank=6, direct_earlier=True)
    metrics = aggregate_metrics([outcome])
    assert metrics["hit_at_5"] == 1.0
    assert metrics["direct_eligible_n"] == 1
    assert metrics["direct_hit_at_5"] == 0.0


def test_no_candidates_empty_query_no_shared_words_and_missing_correct() -> None:
    corpus = _corpus(_issue(1, T0, "red"))
    state = ReplayState(corpus, SETTING)
    state.advance_before(T0)
    assert state.document_count == 0
    assert state.ranked(("red",)) == []
    state.advance_before(T1)
    assert state.ranked(()) == []
    assert state.ranked(("blue",)) == []
    assert first_correct_rank([], {1}) is None


def test_ties_are_stable_and_independent_of_input_order() -> None:
    first = rank_scores([3, 1, 2], [0.5, 0.5, 0.5])
    second = rank_scores([2, 3, 1], [0.5, 0.5, 0.5])
    assert first == second == [(1, 0.5), (2, 0.5), (3, 0.5)]
    assert rank_scores([2, 1], [0.50004, 0.50001]) == [(1, 0.5), (2, 0.5)]
    assert rank_score_map({3: 0.5, 1: 0.5, 2: 0.5}) == first


def test_hit_at_k_and_mrr_at_10() -> None:
    outcomes = [
        _outcome(1),
        _outcome(2),
        _outcome(3),
        _outcome(10),
        _outcome(11),
        _outcome(None),
    ]
    metrics = aggregate_metrics(outcomes)
    assert metrics["n"] == 6
    assert metrics["hit_at_1"] == pytest.approx(1 / 6)
    assert metrics["hit_at_3"] == pytest.approx(3 / 6)
    assert metrics["hit_at_5"] == pytest.approx(3 / 6)
    assert metrics["hit_at_10"] == pytest.approx(4 / 6)
    assert metrics["mrr_at_10"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 10) / 6)


def test_versions_and_error_codes_survive_but_issue_references_do_not() -> None:
    text = "failed #123 with E501 on 3.12.3 https://github.com/org/repo/issues/44"
    tokens = tokenizer("B").tokenize(text)
    assert "123" not in tokens
    assert "44" not in tokens
    assert "e501" in tokens
    assert "3.12.3" in tokens


def test_bm25_formula_uses_distinct_terms_and_lucene_idf() -> None:
    corpus = _corpus(
        _issue(1, T0, "red"),
        _issue(2, T1, "red blue"),
        _issue(3, T2, "red red"),
        _issue(4, T3, "blue"),
    )
    state = ReplayState(corpus, SETTING)
    state.advance_before(T4)
    # Repeating a query term must not change its contribution.
    assert state.scores(["red"]) == state.scores(["red", "red"])
    assert state.raw_scores(["red"])[0] > 0
    expected_doc_3 = (
        math.log(1 + (4 - 3 + 0.5) / (3 + 0.5)) * 4 / (4 + 1.2 * (1 - 0.75 + 0.75 * 4 / 3))
    )
    assert state.scores(["red"])[3] == pytest.approx(expected_doc_3)


def test_scores_grid_matches_individual_scores_exactly() -> None:
    state = ReplayState(_stats_corpus(), SETTING)
    state.advance_before(T5)
    terms = ("red", "blue", "green")
    variants = ((1.2, 0.75), (0.9, 0.5), (1.6, 0.25), (0.9, 0.75))
    grid = state.scores_grid(terms, variants)
    for scores, (k1, b) in zip(grid, variants, strict=True):
        assert scores == state.scores(terms, k1=k1, b=b)


def test_bootstrap_clusters_stay_whole_fixed_seed_and_hand_checked() -> None:
    plan = BootstrapPlan(
        repository="org/repo",
        cluster_ids=(1, 2),
        query_cluster_index=np.asarray([0, 0, 1], dtype=np.int64),
        cluster_sizes=np.asarray([2, 1], dtype=np.int64),
        draws=np.asarray([[2, 0], [1, 1], [0, 2]], dtype=np.int64),
    )
    assert plan.replicate_metric([1, 0, 1]) == pytest.approx([0.5, 2 / 3, 1.0])

    outcomes = [
        _outcome(1, number=1, cluster=10),
        _outcome(2, number=2, cluster=10),
        _outcome(3, number=3, cluster=20),
    ]
    first = build_bootstrap_plans(outcomes, n_samples=32)
    second = build_bootstrap_plans(outcomes, n_samples=32)
    assert np.array_equal(first["org/repo"].draws, second["org/repo"].draws)
    assert np.array_equal(first["org/repo"].cluster_sizes, np.asarray([2, 1]))
    assert BOOTSTRAP_SAMPLES == 10_000
    assert BOOTSTRAP_SEED == 20261224


def test_bootstrap_uses_one_shared_sample_plan_for_all_systems() -> None:
    outcomes = [
        _outcome(1, repository="one", number=1, cluster=1),
        _outcome(2, repository="one", number=2, cluster=1),
        _outcome(3, repository="one", number=3, cluster=2),
        _outcome(4, repository="two", number=1, cluster=1),
        _outcome(5, repository="two", number=2, cluster=2),
    ]
    plans = build_bootstrap_plans(outcomes, n_samples=64)
    first_values = {
        "one": [1.0, 0.0, 0.0],
        "two": [1.0, 0.0],
    }
    second_values = {
        "one": [0.0, 1.0, 1.0],
        "two": [0.0, 1.0],
    }
    first = pooled_replicates(plans, first_values)
    second = pooled_replicates(plans, second_values)
    assert len(first) == len(second) == 64
    assert not np.array_equal(first, second)
    # Re-running with the same plan must reproduce both vectors exactly.
    assert np.array_equal(first, pooled_replicates(plans, first_values))


def test_cross_scoring_uses_only_the_other_repository_choice() -> None:
    chosen = {"astral-sh/uv": 7, "astral-sh/ruff": 19}
    choices = cross_scored_choices(chosen)
    assert choices == {"astral-sh/uv": 19, "astral-sh/ruff": 7}
    assert all(
        choices[repository] == chosen[other]
        for repository, other in [
            ("astral-sh/uv", "astral-sh/ruff"),
            ("astral-sh/ruff", "astral-sh/uv"),
        ]
    )


def test_selection_rule_ties() -> None:
    assert select_setting([(4, 0.5, 0.2), (2, 0.5, 0.2)]) == 2
    assert select_setting([(2, 0.5, 0.2), (1, 0.5, 0.3)]) == 1
    assert select_setting([(0, 0.5, 0.2), (1, 0.6, 0.1)]) == 1


def test_cross_scoring_selection_used_setting_from_other_repository() -> None:
    settings = all_settings()[:2]
    outcomes: dict[tuple[str, str, str, int], tuple[QueryOutcome, ...]] = {}
    aggregate_lookup: dict[tuple[str, str, str, int], dict[str, int | float]] = {}
    ranks = {
        "repo-a": ([1, 5, 2, None], [1, None, None, None]),
        "repo-b": ([1, None, None, None], [1, 5, 2, None]),
    }
    for repository, (setting_zero, setting_one) in ranks.items():
        for index, rank_list in enumerate((setting_zero, setting_one)):
            values = tuple(
                _outcome(rank, repository=repository, number=number)
                for number, rank in enumerate(rank_list, start=1)
            )
            outcomes[("replay", repository, "title", index)] = values
            aggregate_lookup[("replay", repository, "title", index)] = aggregate_metrics(values)
    dataset = EvaluationDataset(
        name="tiny",
        extracted_at="2024-01-01T00:00:00+00:00",
        fingerprint_version="x",
        repositories={},
        queries=(),
        excluded_sources=(),
    )
    selection = _selection(dataset, settings, outcomes, aggregate_lookup, ("repo-a", "repo-b"))
    assert selection["chosen_on"]["repo-a"]["setting_index"] == 0
    assert selection["chosen_on"]["repo-b"]["setting_index"] == 1
    assert selection["cross_scored"]["repo-a"]["setting_index"] == 1
    assert selection["cross_scored"]["repo-b"]["setting_index"] == 0


def test_snapshot_uses_whole_repository_statistics_but_filters_candidates() -> None:
    corpus = _corpus(
        _issue(1, T0, "red"),
        _issue(2, T1, "red", "blue"),
        _issue(3, T2, "blue"),
    )
    query = _query(2, (1,), 1)
    snapshot = snapshot_outcomes(corpus, [query], SETTING, "title")[0]
    assert snapshot.top10 and snapshot.top10[0] == 1
    assert 3 not in snapshot.top10


def test_replay_ranking_agrees_with_bm25s_snapshot_index() -> None:
    def hours(value: int) -> datetime:
        return T0 + timedelta(hours=value)

    corpus = _corpus(
        _issue(
            1,
            T0,
            "red red",
            "blue",
            title_versions=((T0, "red red"), (hours(5), "green"), (hours(14), "red green")),
            body_versions=((T0, "blue"), (hours(7), "red blue"), (hours(18), None)),
            current_title="green",
            current_body=None,
        ),
        _issue(
            2,
            hours(2),
            "red blue",
            "green",
            title_versions=((hours(2), "red blue"), (hours(9), "blue blue")),
            body_versions=((hours(2), "green"), (hours(11), "red green")),
        ),
        _issue(
            3,
            hours(4),
            "blue",
            "blue blue",
            title_versions=((hours(4), "blue"), (hours(16), "blue red")),
        ),
        _issue(
            4,
            hours(8),
            "green red",
            "",
            body_versions=((hours(8), ""), (hours(19), "red red")),
        ),
        _issue(
            5,
            hours(12),
            "blue red",
            "red",
            title_versions=((hours(12), "blue red"), (hours(17), "red")),
        ),
        _issue(6, hours(16), "green", "red red"),
    )
    settings = (
        SETTING,
        BM25Setting("B", "title_body", 4, 0.9, 0.5),
        BM25Setting("A", "title_only", None, 1.6, 0.25),
        BM25Setting("B", "title_only", None, 1.2, 0.75),
    )
    for setting in settings:
        query_terms = tokenizer(setting.tokenizer).tokenize("red blue green")
        state = ReplayState(corpus, setting)
        for hour in range(1, 21):
            moment = hours(hour)
            state.advance_before(moment)
            numbers = state.document_numbers
            index = SnapshotIndex(
                numbers=numbers,
                title_tokens=[
                    cached_tokens(
                        setting.tokenizer,
                        corpus.by_number[n].text_before("title", moment),
                    )
                    for n in numbers
                ],
                body_tokens=[
                    cached_tokens(
                        setting.tokenizer,
                        corpus.by_number[n].text_before("body", moment),
                    )
                    for n in numbers
                ],
                setting=setting,
            )
            expected = index.raw_scores(query_terms)
            actual = state.raw_scores(query_terms)
            assert all(abs(a - e) <= 0.0001 for a, e in zip(actual, expected, strict=True)), (
                setting,
                moment,
                actual,
                expected,
            )
