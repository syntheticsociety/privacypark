"""Noise calibration for RAP++'s actual selection and measurement calls."""

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("jax")

from privacypark.vendors.rappp.dataloading.dataset import Dataset
from privacypark.vendors.rappp.dataloading.domain import Domain
from privacypark.vendors.rappp.mechanisms.rap_pp import RAPpp, RAPppConfiguration
from privacypark.vendors.rappp.modules.marginal_queries import MarginalQueryClass
from privacypark.vendors.rappp.privacy_budget_tracking import privacy_util


@pytest.mark.parametrize("top_q", [1, 2])
def test_noise_covers_selection_and_history(mocker, top_q) -> None:
    domain = Domain(list("abcd"), [2] * 4, None)
    data = Dataset(
        pd.DataFrame({col: [(row >> bit) & 1 for row in range(10)] for bit, col in enumerate(domain.attrs)}), domain
    )
    config = RAPppConfiguration(top_q=top_q, get_dp_select_epochs=lambda domain: 3)
    mechanism = RAPpp([config], [MarginalQueryClass(2)], num_generated_points=10)
    mechanism.initialize(data, seed=0)
    mocker.patch.object(mechanism, "projection_mechanism", side_effect=lambda args, data, **kwargs: data)
    select = mocker.spy(privacy_util, "select_noisy_q")
    measure = mocker.spy(privacy_util, "gaussian_mechanism")
    gumbel = mocker.spy(np.random, "gumbel")

    mechanism.train(epsilon=1.0, seed=0, delta=1e-6)

    history = []
    budget = mechanism.rho / 6  # three epochs, each split between selection and measurement
    sensitivity = 2 * np.sqrt(top_q) / mechanism.num_points
    assert select.call_count == measure.call_count == gumbel.call_count == 3
    for selected, selection, measurement, noise in zip(
        select.spy_return_list, select.call_args_list, measure.call_args_list, gumbel.call_args_list, strict=True
    ):
        history.extend(selected)
        np.testing.assert_array_equal(measurement.args[1], np.asarray(mechanism.STAT[0].true_D_stats)[history])
        assert measurement.kwargs["sensitivity"] == pytest.approx(np.sqrt(2 * len(history)) / mechanism.num_points)
        assert measurement.kwargs["query_select_budget"] == selection.kwargs["query_select_budget"] == budget
        assert selection.kwargs["sensitivity"] == pytest.approx(sensitivity)
        assert noise.kwargs["scale"] == pytest.approx(sensitivity / np.sqrt(2 * budget))
