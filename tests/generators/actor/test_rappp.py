from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.base import DEFAULT_DELTA
from privacypark.generators.actors.rappp import RAPppActor

from tests.generators.actor.helpers import MockModel


DATA = pd.DataFrame({"minmax__x": [0.1, 0.5], "ordinal_auto__c": [0, 1]})
BOUNDS = {"minmax__x": {"min": 0.0, "max": 1.0}, "ordinal_auto__c": {"categories": [0, 1, 2]}}


def fit(model: Mock, **fit_params) -> RAPppActor:
    actor = RAPppActor("rappp")
    actor.set_bounds(BOUNDS)
    actor.fit(model, DATA, **fit_params)
    return actor


def test_rejects_an_impossible_delta() -> None:
    with pytest.raises(ValueError, match="delta"):
        fit(Mock(), epsilon=1.0, delta=1.0)


def test_passes_the_shared_delta_and_records_the_budget() -> None:
    model = Mock(run_info={"delta": DEFAULT_DELTA, "cdp_rho": 0.01})

    actor = fit(model, epsilon=1.0)

    assert model.fit.call_args.kwargs == {
        "epsilon": 1.0,
        "delta": DEFAULT_DELTA,
        "categories": {"ordinal_auto__c": [0, 1, 2]},
    }
    assert actor.run_metadata == {"epsilon": 1.0, "delta": DEFAULT_DELTA, "cdp_rho": 0.01}


@pytest.mark.parametrize("epsilon", [0.0, -1.0])
def test_rejects_invalid_epsilon(epsilon: float) -> None:
    model = Mock(epsilon=epsilon)

    with pytest.raises(ValueError, match="epsilon"):
        fit(model)

    model.fit.assert_not_called()


def test_uses_epsilon_and_default_delta() -> None:
    model = Mock(epsilon=2.0, run_info={"delta": DEFAULT_DELTA, "cdp_rho": 0.02})

    actor = fit(model, delta=None)

    model.fit.assert_called_once_with(DATA, epsilon=2.0, delta=DEFAULT_DELTA, categories={"ordinal_auto__c": [0, 1, 2]})
    assert actor.run_metadata == {"epsilon": 2.0, "delta": DEFAULT_DELTA, "cdp_rho": 0.02}


def test_passes_the_population_categories() -> None:
    model = Mock(run_info={})

    fit(model, epsilon=1.0)

    assert model.fit.call_args.kwargs["categories"] == {"ordinal_auto__c": [0, 1, 2]}


def test_requires_bounds() -> None:
    with pytest.raises(ValueError, match="bounds"):
        RAPppActor("rappp").fit(Mock(), DATA, epsilon=1.0)


TABLE = pd.DataFrame({"minmax__x": [0.1], "ordinal_auto__a": [0], "nominal_as_ordinal_auto__b": [1]})
TABLE_BOUNDS = {"ordinal_auto__a": {"categories": [0, 1, 2]}, "nominal_as_ordinal_auto__b": {"categories": [0, 1]}}


def built(mocker: Mock, **model_params) -> tuple[RAPppActor, dict]:
    actor = RAPppActor("rappp", model_params=model_params)
    actor.set_bounds(TABLE_BOUNDS)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)
    return actor, actor.build_model(TABLE, **actor._model_params).init_kwargs


def test_takes_the_target_by_its_original_name(mocker: Mock) -> None:
    actor, kwargs = built(mocker, target="a")

    assert kwargs["target_columns"] == ["ordinal_auto__a"]
    assert actor.run_metadata["target"] == "a"


def test_upstream_code_selects_target(mocker: Mock) -> None:
    actor, kwargs = built(mocker)

    assert "target_columns" not in kwargs
    assert "target" not in actor.run_metadata


def test_rejects_a_target_that_is_not_a_categorical_column(mocker: Mock) -> None:
    with pytest.raises(ValueError, match="'x' must name one categorical column"):
        built(mocker, target="x")
