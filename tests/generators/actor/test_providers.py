import sys

from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.core.exceptions import UnknownParameterError
from privacypark.generators.registry import GeneratorRegistry

from .helpers import MockModel


PROVIDERS = ["builtin", "sdv", "synthcity", "dpart", "rap", "ctabgan", "privatepgm", "tablediffusion"]


def actor_class(provider: str) -> type:
    return GeneratorRegistry.provider_config(provider).actor


@pytest.mark.parametrize(
    "actor_config",
    [
        ("synthcity", "aim", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("synthcity", "dpgan", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("synthcity", "pategan", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("synthcity", "privbayes", {"epsilon": 2.0}, {}),
        ("privatepgm", "aim", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("privatepgm", "mst", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("rap", "rapsoftmax", {}, {"epsilon": 2.0, "delta": 3e-6}),
    ],
)
def test_dp_parameters_are_forwarded(
    actor_config: tuple[str, str, dict, dict],
    sample_dataframe: pd.DataFrame,
    mocker: Mock,
) -> None:
    provider, model_name, model_params, fit_params = actor_config
    actor = actor_class(provider)(model_name, model_params=model_params, fit_params=fit_params)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model = actor.fit_model(sample_dataframe)

    assert model.init_kwargs == model_params
    assert model.fit_kwargs == fit_params


def test_ctabgan_sets_privacy_parameters(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor = actor_class("ctabgan")("ctabganplusdp", fit_params={"eps": 2.0, "delta": 3e-6})
    model = MockModel()
    mocker.patch.object(actor, "build_model", return_value=model)
    module = sys.modules[actor.__class__.__module__]
    compute_sigma = mocker.patch.object(module, "compute_sigma", return_value=4.0)

    actor.fit_model(sample_dataframe)

    assert compute_sigma.call_args.args[0] is model
    assert compute_sigma.call_args.args[2:] == (2.0, 3e-6)
    assert (model.sigma, model.target_delta) == (4.0, 3e-6)


def test_ctabgan_uses_sigma_from_fit_params(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor = actor_class("ctabgan")("ctabganplusdp", fit_params={"sigma": 4.0, "delta": 3e-6})
    model = MockModel()
    mocker.patch.object(actor, "build_model", return_value=model)

    actor.fit_model(sample_dataframe)

    assert (model.sigma, model.target_delta) == (4.0, 3e-6)


def test_ctabgan_rejects_unknown_fit_params() -> None:
    with pytest.raises(
        UnknownParameterError, match=r"Unknown fit_params 'epss'.*delta, eps, infer_column_types, sigma"
    ):
        actor_class("ctabgan")("ctabganplusdp", fit_params={"epss": 2.0})


@pytest.mark.parametrize("model_name", ["aim", "mst"])
def test_privatepgm_models_store_privacy_parameters(model_name: str) -> None:
    actor = actor_class("privatepgm")(model_name, model_params={"epsilon": 2.0, "delta": 3e-6})
    model = actor.get_model_instance()

    assert (model.epsilon, model.delta) == (2.0, 3e-6)


def test_rapsoftmax_uses_privacy_parameters(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor = actor_class("rap")("rapsoftmax", fit_params={"epsilon": 2.0, "delta": 3e-6, "T": 7})
    model = actor.get_model_instance()
    mocker.patch.object(actor, "build_model", return_value=model)
    model.generator = Mock()
    answers = Mock()
    query_manager = Mock()
    query_manager.get_answers.return_value = answers
    mocker.patch.object(model, "prepare_model", return_value=(Mock(), query_manager, {"lr": 0.1}))
    budget = mocker.patch("privacypark.vendors.rap.get_per_round_budget_zCDP", return_value=(0.2, 0.3))
    algorithm = mocker.patch("privacypark.vendors.rap.IterAlgoRAPSoftmax")

    actor.fit_model(sample_dataframe)

    budget.assert_called_once_with(2.0, 3e-6, 14, alpha=0.5)
    algorithm.return_value.fit.assert_called_once_with(answers.to.return_value)


@pytest.mark.parametrize("model_name", ["dpattentionvae", "dpattentiongan", "dpautogan", "pategan", "tablediffusion"])
def test_tablediffusion_passes_privacy_parameters(
    model_name: str, sample_dataframe: pd.DataFrame, mocker: Mock
) -> None:
    class TableDiffusionModel(MockModel):
        def fit(self, df, *, n_epochs, epsilon):
            self.fit_kwargs = {"n_epochs": n_epochs, "epsilon": epsilon}

    actor = actor_class("tablediffusion")(
        model_name, model_params={"epoch_target": 2, "epsilon_target": 3.0, "delta": 4e-6}
    )
    mocker.patch.object(actor, "_get_model_cls", return_value=TableDiffusionModel)

    model = actor.fit_model(sample_dataframe)

    assert (model.init_kwargs["epsilon_target"], model.init_kwargs["delta"]) == (3.0, 4e-6)
    assert model.fit_kwargs["epsilon"] == 3.0


def test_sdv_actor_sets_column_types_without_guessing(mocker: Mock) -> None:
    metadata = Mock()
    metadata_class = Mock()
    metadata_class.load_from_dict.return_value = metadata
    mocker.patch.dict(sys.modules, {"sdv.metadata": Mock(Metadata=metadata_class)})
    actor = actor_class("sdv")("mock_model")
    mocker.patch.object(actor, "_get_model_cls", return_value=Mock())
    data = pd.DataFrame(
        {
            "customer_id": ["A-1", "B-2", "C-3"],
            "event_date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "value": [1.0, 2.0, 3.0],
        }
    )

    actor.fit_model(data)

    metadata_class.load_from_dict.assert_called_once_with(
        {
            "columns": {
                "customer_id": {"sdtype": "categorical"},
                "event_date": {"sdtype": "categorical"},
                "value": {"sdtype": "numerical"},
            }
        }
    )
    metadata_class.detect_from_dataframe.assert_not_called()


BUILD_DEFAULTS = {"tablediffusion": {"epoch_target": 100, "mlflow_logging": False}}


@pytest.mark.parametrize("provider", PROVIDERS)
def test_actor_get_model_instance(provider: str, mocker: Mock) -> None:
    actor = actor_class(provider)("mock_model", model_params={"extra_model": "val"})
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)
    if provider == "sdv":
        mocker.patch.object(actor, "generate_metadata", return_value=Mock())

    model_instance = actor.get_model_instance()

    assert isinstance(model_instance, MockModel)
    expected = {"extra_model": "val", **BUILD_DEFAULTS.get(provider, {})}
    assert {key: model_instance.init_kwargs[key] for key in expected} == expected
