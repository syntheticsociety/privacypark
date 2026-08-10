"""Tests for the fixed dpmm adapter policy."""

from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.core.exceptions import UnknownParameterError
from privacypark.generators.actors.dpmm import PROCESSING_FRACTION, DPMMActor, build_domain


def frame(**columns) -> pd.DataFrame:
    return pd.DataFrame(columns)


def actor(model_params=None, fit_params=None) -> DPMMActor:
    return DPMMActor("mst", model_params=model_params or {}, fit_params=fit_params or {})


def test_domain_has_only_ranges_and_dense_codes() -> None:
    data = frame(minmax__age=[0.0, 1.0], ordinal_auto__city=[0, 2])
    bounds = {
        "minmax__age": {"min": 0.0, "max": 1.0},
        "ordinal_auto__city": {"min": 0.0, "max": 2.0},
    }

    domain, categorical = build_domain(bounds, data)

    assert domain == {
        "minmax__age": {"lower": 0.0, "upper": 1.0},
        "ordinal_auto__city": {"categories": [0, 1, 2]},
    }
    assert categorical == ["ordinal_auto__city"]


def test_constant_columns_remain_categories() -> None:
    data = frame(minmax__constant=[0.0, 0.0])
    domain, categorical = build_domain({"minmax__constant": {"categories": [0.0]}}, data)

    assert domain == {"minmax__constant": {"categories": [0.0]}}
    assert categorical == ["minmax__constant"]


def test_fitting_requires_complete_bounds() -> None:
    instance = actor()
    instance.set_bounds({"minmax__age": {"min": 0.0, "max": 1.0}})

    with pytest.raises(ValueError, match="surprise"):
        instance.prepare_data(frame(minmax__age=[0.0, 1.0], surprise=[1, 2]))


def test_category_codes_must_fit_the_bounds() -> None:
    instance = actor()
    instance.set_bounds({"ordinal_auto__city": {"min": 0.0, "max": 1.0}})

    with pytest.raises(ValueError, match="outside its bounds"):
        instance.prepare_data(frame(ordinal_auto__city=[0, 2]))


def test_model_reserves_a_fixed_processing_budget(mocker: Mock) -> None:
    instance = actor()
    model_cls = mocker.patch.object(instance, "_get_model_cls", return_value=Mock()).return_value

    instance.build_model(frame(), epsilon=2.0)

    kwargs = model_cls.call_args.kwargs
    assert kwargs["epsilon"] == pytest.approx(2.0 * (1 - PROCESSING_FRACTION))
    assert kwargs["proc_epsilon"] == pytest.approx(2.0 * PROCESSING_FRACTION)


@pytest.mark.parametrize(
    ("section", "params"),
    [
        ("model", {"proc_epsilon": None}),
        ("model", {"binner_type": "uniform"}),
        ("model", {"disable_processing": True}),
        ("fit", {"public": True}),
    ],
)
def test_processing_policy_cannot_be_overridden(section: str, params: dict) -> None:
    with pytest.raises(UnknownParameterError):
        DPMMActor("mst", **{f"{section}_params": params})
