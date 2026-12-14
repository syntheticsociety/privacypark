import numpy as np
import pandas as pd
import pytest

from privacypark.generators.actors.tablediffusion import TableDiffusionActor

from .helpers import MockModel


class TableDiffusionModel(MockModel):
    def fit(self, df, *, n_epochs, epsilon, discrete_columns):
        self.data = df

    def sample(self, *, n):
        return self.data.head(n).copy()


def fit_actor(data, mocker):
    actor = TableDiffusionActor("tablediffusion", model_params={"epoch_target": 2, "epsilon_target": 1.0})
    mocker.patch.object(actor, "_get_model_cls", return_value=TableDiffusionModel)
    return actor, actor.fit_model(data)


@pytest.mark.parametrize("dtype", [int, float])
def test_preserves_encoded_columns_and_types(dtype, mocker):
    data = pd.DataFrame(
        {
            "ordinal__level": np.arange(60, dtype=dtype),
            "nominal_as_ordinal__category": np.arange(60, dtype=dtype),
            "minmax__value": np.linspace(0, 1, 60),
            "kbin__value": np.arange(60) % 2,
        }
    )

    actor, model = fit_actor(data, mocker)

    pd.testing.assert_frame_equal(actor.generate(model, len(data)), data)


@pytest.mark.parametrize(
    "columns",
    [
        {"code": [0, 1, 2], "flag": [True, False, True], "value": [0.1, 0.5, 0.2]},
        {"minmax__value": [0.0, 0.5, 1.0], "kbin__value": [0, 1, 2]},
    ],
    ids=["mixed", "continuous"],
)
def test_preserves_columns_and_types(columns, mocker):
    data = pd.DataFrame(columns)

    actor, model = fit_actor(data, mocker)

    pd.testing.assert_frame_equal(actor.generate(model, len(data)), data)


@pytest.mark.parametrize("model_params", [{}, {"epsilon_target": None}], ids=["missing", "null"])
def test_requires_a_privacy_budget(model_params, mocker):
    actor = TableDiffusionActor("tablediffusion", model_params=model_params)
    mocker.patch.object(actor, "_get_model_cls", return_value=TableDiffusionModel)

    with pytest.raises(ValueError, match="Set a positive 'epsilon_target' in model_params"):
        actor.fit_model(pd.DataFrame({"minmax__value": [0.0, 1.0]}))

    assert "dp_accounting" not in actor.run_metadata


@pytest.mark.parametrize(
    ("model_name", "excluded"),
    [("tablediffusion", "quantiles"), ("wgan", "ranges"), ("pategan", "ranges"), ("dpautogan", "ranges")],
)
def test_privacy_status(model_name, excluded, mocker, caplog):
    actor = TableDiffusionActor(model_name)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    actor.build_model(pd.DataFrame(), epsilon_target=1.0)

    assert actor.run_metadata["dp_accounting"] == "incomplete"
    assert f"{model_name} privacy accountant excludes categories and {excluded}" in caplog.text
