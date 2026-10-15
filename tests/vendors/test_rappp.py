"""RAP++ on the population domain, with the authors' defaults."""

import numpy as np
import pandas as pd
import pytest

from .helpers import make_actor, skip_unless_active


pytestmark = skip_unless_active("rappp")

FAST = {"num_random_projections": 200, "projection_epochs": 2, "marginal_epochs": 2}


def fitted(data: pd.DataFrame, bounds: dict, **model_params):
    actor = make_actor("rappp", "rappp", {**FAST, **model_params}, {"epsilon": 1000.0})
    actor.set_bounds(bounds)
    return actor, actor.fit_model(data)


def test_categories_and_ranges_come_from_the_bounds() -> None:
    data = pd.DataFrame({"minmax__x": [0.2, 0.4, 0.6] * 10, "ordinal_auto__c": [0, 1, 2] * 10})
    bounds = {"minmax__x": {"min": 0.0, "max": 1.0}, "ordinal_auto__c": {"categories": [0, 1, 2, 3]}}

    _, model = fitted(data, bounds, target="c")

    x, c = model._transformer.meta
    assert (x["min"], x["max"]) == (0, 1)
    assert c["i2s"] == [0, 1, 2, 3]


def test_defaults_follow_the_authors() -> None:
    from privacypark.vendors.rappp import RAPppModel

    model = RAPppModel()

    assert (model.num_generated_points, model.oversample, model.max_number_rows) == (1000, 40, 2000)
    assert (model.num_random_projections, model.max_number_queries) == (200_000, 256)
    assert model.algorithm == "RAP++"


def test_a_relaxed_row_becomes_forty_rows_in_proportion() -> None:
    from privacypark.vendors.rappp.dataloading.dataloading_util import get_upsampled_dataset_from_relaxed
    from privacypark.vendors.rappp.dataloading.domain import Domain

    relaxed = np.array([[0.25, 0.75, 0.5]])

    rows = get_upsampled_dataset_from_relaxed(relaxed, Domain(["c", "x"], [2, 1], None), oversample=40).df

    assert rows["c"].value_counts().to_dict() == {1: 30, 0: 10}
    assert (rows["x"] == 0.5).all()


@pytest.mark.parametrize(("options", "algorithm", "phases"), [({}, "RAP++", 2), ({"algorithm": "RAP"}, "RAP", 1)])
def test_algorithm_is_explicit(mocker, options, algorithm, phases) -> None:
    mechanism = mocker.patch("privacypark.vendors.rappp.RAPpp")
    data = pd.DataFrame({"ordinal_auto__a": [0, 1, 2] * 10, "ordinal_auto__b": [0, 1] * 15})
    bounds = {"ordinal_auto__a": {"categories": [0, 1, 2]}, "ordinal_auto__b": {"categories": [0, 1]}}

    fitted(data, bounds, **options)

    assert mechanism.call_args.kwargs["name"] == algorithm
    configurations, statistics = mechanism.call_args.args
    assert len(configurations) == len(statistics) == phases


def test_batch_limits_reach_both_query_classes(mocker) -> None:
    mechanism = mocker.patch("privacypark.vendors.rappp.RAPpp")
    data = pd.DataFrame({"ordinal_auto__a": [0, 1], "minmax__x": [0.2, 0.8]})
    bounds = {"ordinal_auto__a": {"categories": [0, 1]}, "minmax__x": {"min": 0, "max": 1}}

    _, model = fitted(data, bounds, max_number_rows=7, max_number_queries=3)

    _, query_classes = mechanism.call_args.args
    assert [queries.max_number_rows for queries in query_classes] == [7, 7]
    assert query_classes[1].max_number_queries == 3
    assert (model.run_info["max_number_rows"], model.run_info["max_number_queries"]) == (7, 3)


def test_unknown_algorithm_is_rejected() -> None:
    from privacypark.vendors.rappp import RAPppModel

    with pytest.raises(ValueError, match="algorithm must be"):
        RAPppModel(algorithm="rap")


def test_threshold_queries_are_conditioned_on_the_target() -> None:
    data = pd.DataFrame({"minmax__x": np.linspace(0, 1, 30), "ordinal_auto__a": [0, 1, 2] * 10})
    bounds = {"minmax__x": {"min": 0.0, "max": 1.0}, "ordinal_auto__a": {"categories": [0, 1, 2]}}

    actor, model = fitted(data, bounds, target="a")

    assert (actor.run_metadata["algorithm"], actor.run_metadata["target"]) == ("RAP++", "a")
    assert model._mechanism.STAT[1].true_D_stats.shape == (FAST["num_random_projections"], 3)


@pytest.mark.parametrize(("columns", "sizes"), [(["x", "a"], [1, 3]), (["a", "b"], [3, 2])])
def test_threshold_queries_require_continuous_columns_and_targets(columns, sizes) -> None:
    from privacypark.vendors.rappp.dataloading.domain import Domain
    from privacypark.vendors.rappp.modules.random_features_linear import RandomFeaturesLinear

    with pytest.raises(ValueError, match="categorical target"):
        RandomFeaturesLinear(Domain(columns, sizes, None), num_random_projections=10)


def test_threshold_queries_default_to_binary_columns() -> None:
    from privacypark.vendors.rappp.dataloading.domain import Domain
    from privacypark.vendors.rappp.modules.random_features_linear import RandomFeaturesLinear

    queries = RandomFeaturesLinear(Domain(["x", "a", "b"], [1, 3, 2], None), num_random_projections=10)

    assert queries.conditional_cols_len == 1
    np.testing.assert_array_equal(queries._cat_idx_matrix, [[4, 5]])


def test_k_counts_only_the_columns_that_are_not_targets() -> None:
    from privacypark.vendors.rappp.dataloading.domain import Domain
    from privacypark.vendors.rappp.modules.marginal_queries import MarginalStatistics

    statistics = MarginalStatistics(Domain(["a", "t"], [3, 2], ["t"]), k=2)

    assert statistics.workload == [("a", "t")]


def test_unconditional_marginals_include_target_columns() -> None:
    from privacypark.vendors.rappp.dataloading.domain import Domain
    from privacypark.vendors.rappp.modules.marginal_queries import MarginalStatistics

    statistics = MarginalStatistics(Domain(["a", "t"], [3, 2], ["t"]), k=2, conditional=False)

    assert statistics.workload == [("a", "t")]
    answers = statistics.get_exact_statistics_fn(1)(np.array([0]), np.array([[1, 0, 0, 0, 1]]))
    np.testing.assert_array_equal(answers, [[0, 1, 0, 0, 0, 0]])
