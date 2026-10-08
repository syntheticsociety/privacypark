import numpy as np
import pandas as pd
import pytest

from privacypark.generators.actors.tablediffusion import TableDiffusionActor

from .helpers import MockModel


class TableDiffusionModel(MockModel):
    def fit(self, df, *, n_epochs, epsilon, discrete_columns):
        self.data = df
        self.discrete_columns = discrete_columns

    def sample(self, *, n):
        return self.data.head(n).copy()


@pytest.mark.parametrize("count", [50, 60])
@pytest.mark.parametrize("dtype", [int, float])
def test_tablediffusion_identifies_discrete_columns_by_encoder_prefix(count, dtype, mocker) -> None:
    data = pd.DataFrame(
        {
            "ordinal__level": np.arange(count, dtype=dtype),
            "nominal_as_ordinal__category": np.arange(count, dtype=dtype),
            "minmax__value": np.linspace(0, 1, count),
            "kbin__value": np.arange(count) % 2,
        }
    )
    actor = TableDiffusionActor("tablediffusion", model_params={"epsilon_target": 1.0})
    mocker.patch.object(actor, "_get_model_cls", return_value=TableDiffusionModel)

    model = actor.fit_model(data)

    assert model.discrete_columns == ["ordinal__level", "nominal_as_ordinal__category"]
    assert all(model.data[column].dtype == object for column in model.discrete_columns)
    pd.testing.assert_series_equal(actor.generate(model, 2).dtypes, data.dtypes)


def test_tablediffusion_adds_and_removes_dummy_when_no_discrete_columns(mocker) -> None:
    data = pd.DataFrame({"minmax__value": [0.0, 0.5, 1.0], "kbin__value": [0, 1, 2]})
    actor = TableDiffusionActor("tablediffusion", model_params={"epsilon_target": 1.0})
    mocker.patch.object(actor, "_get_model_cls", return_value=TableDiffusionModel)

    model = actor.fit_model(data)

    assert model.discrete_columns == ["_tablediffusion_dummy_"]
    pd.testing.assert_frame_equal(actor.generate(model, len(data)), data)
