import sys

from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock

import pandas as pd
import pytest

import privacypark.generators.actor as actor_module

from privacypark.generators.actor import AbstractActor, ModelNotFoundError, ModelProtocol


ACTOR_CLASSES = [
    actor_module.BuiltinActor,
    actor_module.SDVActor,
    actor_module.SynthCityActor,
    actor_module.DPartActor,
    actor_module.RAPActor,
    actor_module.CTABGANActor,
    actor_module.PrivatePGMActor,
    actor_module.TableDiffusionActor,
]


class MockModel(ModelProtocol):
    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.fit_kwargs = {}

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> "MockModel":
        self.fit_kwargs = kwargs
        return self

    def sample(self, count: int, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame({"synth_col": range(count)})


class ConcreteTestActor(AbstractActor):
    MODEL_PARAMS: ClassVar[dict[str, str]] = {"model_base": "default"}
    FIT_PARAMS: ClassVar[dict[str, str]] = {"fit_base": "default"}
    GEN_PARAMS: ClassVar[dict[str, str]] = {"gen_base": "default"}

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        if model_name == "mock_model":
            return MockModel
        raise ModelNotFoundError(model_name)


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame({"col1": [1, 2, 3], "col2": ["A", "B", "A"]})


@pytest.fixture
def sample_csv_path(tmp_path: Path, sample_dataframe: pd.DataFrame) -> Path:
    path = tmp_path / "test_data.csv"
    sample_dataframe.to_csv(path, index=False)
    return path


def test_abstract_actor_init_params() -> None:
    """Verify parameters are stored correctly during initialization."""
    actor = ConcreteTestActor(
        "mock_model",
        model_params={"model_p1": 1},
        fit_params={"fit_p1": 2},
        gen_params={"gen_p1": 3},
    )

    assert actor._model_name == "mock_model"
    assert actor._model_params == {"model_base": "default", "model_p1": 1}
    assert actor._fit_params == {"fit_base": "default", "fit_p1": 2}
    assert actor._gen_params == {"gen_base": "default", "gen_p1": 3}


def test_abstract_actor_get_model_instance() -> None:
    """Verify get_model_instance creates the model with correct params."""
    actor = ConcreteTestActor("mock_model", model_params={"extra_model": "val"})
    model_instance = actor.get_model_instance(runtime_arg="runtime_val")

    assert isinstance(model_instance, MockModel)
    expected_params = {"model_base": "default", "extra_model": "val", "runtime_arg": "runtime_val"}
    assert model_instance.init_kwargs == expected_params


def test_abstract_actor_fit_model(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    """Verify fit_model calls model.fit with correct data and params."""
    actor = ConcreteTestActor("mock_model", fit_params={"extra_fit": "val"})
    mock_model = Mock(spec=MockModel)
    mocker.patch.object(actor, "get_model_instance", return_value=mock_model)

    result = actor.fit_model(sample_dataframe)

    mock_model.fit.assert_called_once_with(sample_dataframe, fit_base="default", extra_fit="val")
    assert result is mock_model


@pytest.mark.parametrize(
    "actor_config",
    [
        (actor_module.SynthCityActor, "aim", {"epsilon": 2.0, "delta": 3e-6}, {}),
        (actor_module.SynthCityActor, "dpgan", {"epsilon": 2.0, "delta": 3e-6}, {}),
        (actor_module.SynthCityActor, "pategan", {"epsilon": 2.0, "delta": 3e-6}, {}),
        (actor_module.SynthCityActor, "privbayes", {"epsilon": 2.0}, {}),
        (actor_module.PrivatePGMActor, "aim", {"epsilon": 2.0, "delta": 3e-6}, {}),
        (actor_module.PrivatePGMActor, "mst", {"epsilon": 2.0, "delta": 3e-6}, {}),
        (actor_module.RAPActor, "rapsoftmax", {}, {"epsilon": 2.0, "delta": 3e-6}),
    ],
)
def test_dp_parameters_are_forwarded(actor_config, sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor_class, model_name, model_params, fit_params = actor_config
    actor = actor_class(model_name, model_params=model_params, fit_params=fit_params)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model = actor.fit_model(sample_dataframe)

    assert model.init_kwargs == model_params
    assert model.fit_kwargs == fit_params


def test_ctabgan_sets_privacy_parameters(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor = actor_module.CTABGANActor("ctabganplusdp", fit_params={"eps": 2.0, "delta": 3e-6})
    model = MockModel()
    mocker.patch.object(actor, "get_model_instance", return_value=model)
    compute_sigma = mocker.patch.object(actor_module, "compute_sigma", return_value=4.0)

    actor.fit_model(sample_dataframe)

    assert compute_sigma.call_args.args[0] is model
    assert compute_sigma.call_args.args[2:] == (2.0, 3e-6)
    assert (model.sigma, model.target_delta) == (4.0, 3e-6)


def test_ctabgan_uses_sigma_from_fit_params(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor = actor_module.CTABGANActor("ctabganplusdp", fit_params={"sigma": 4.0, "delta": 3e-6})
    model = MockModel()
    mocker.patch.object(actor, "get_model_instance", return_value=model)

    actor.fit_model(sample_dataframe)

    assert (model.sigma, model.target_delta) == (4.0, 3e-6)


@pytest.mark.parametrize("model_name", ["aim", "mst"])
def test_privatepgm_models_store_privacy_parameters(model_name) -> None:
    model = actor_module.PrivatePGMActor(model_name, model_params={"epsilon": 2.0, "delta": 3e-6}).get_model_instance()

    assert (model.epsilon, model.delta) == (2.0, 3e-6)


def test_rapsoftmax_uses_privacy_parameters(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor = actor_module.RAPActor("rapsoftmax", fit_params={"epsilon": 2.0, "delta": 3e-6, "T": 7})
    model = actor.get_model_instance()
    mocker.patch.object(actor, "get_model_instance", return_value=model)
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
def test_tablediffusion_passes_privacy_parameters(model_name, sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    class TableDiffusionModel(MockModel):
        def fit(self, df, *, n_epochs, epsilon):
            self.fit_kwargs = {"n_epochs": n_epochs, "epsilon": epsilon}

    actor = actor_module.TableDiffusionActor(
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
    model = Mock(spec=MockModel)
    actor = actor_module.SDVActor("mock_model")
    mocker.patch.object(actor, "get_model_instance", return_value=model)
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


def test_abstract_actor_generate_data(mocker: Mock) -> None:
    """Verify generate_data calls model.sample with correct count and params."""
    actor = ConcreteTestActor("mock_model", gen_params={"extra_gen": "val"})
    mock_model = Mock(spec=MockModel)

    actor.generate_data(mock_model, 100)

    mock_model.sample.assert_called_once_with(100, gen_base="default", extra_gen="val")


def test_abstract_actor_fit_and_generate_df(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    """Verify fit_and_generate calls fit and generate with df input."""
    actor = ConcreteTestActor("mock_model")
    mock_model = Mock(spec=MockModel)
    mocker.patch.object(actor, "fit_model", return_value=mock_model)
    mock_generate = mocker.patch.object(actor, "generate_data")

    actor.fit_and_generate(sample_dataframe, 50)

    mock_generate.assert_called_once_with(mock_model, 50)


def test_abstract_actor_fit_and_generate_path(
    sample_csv_path: Path, sample_dataframe: pd.DataFrame, mocker: Mock
) -> None:
    """Verify fit_and_generate calls fit and generate with path input."""
    actor = ConcreteTestActor("mock_model")
    mock_model = Mock(spec=MockModel)
    mock_fit = mocker.patch.object(actor, "fit_model", return_value=mock_model)
    mock_generate = mocker.patch.object(actor, "generate_data")

    actor.fit_and_generate(sample_csv_path, 50)

    pd.testing.assert_frame_equal(mock_fit.call_args[0][0], sample_dataframe)
    mock_generate.assert_called_once_with(mock_model, 50)


def test_abstract_actor_fit_and_generate_default_count(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    """Verify fit_and_generate uses data shape[0] as default count."""
    actor = ConcreteTestActor("mock_model")
    mock_model = Mock(spec=MockModel)
    mocker.patch.object(actor, "fit_model", return_value=mock_model)
    mock_generate = mocker.patch.object(actor, "generate_data")

    actor.fit_and_generate(sample_dataframe)

    mock_generate.assert_called_once_with(mock_model, len(sample_dataframe))


@pytest.mark.parametrize("actor_cls", ACTOR_CLASSES)
def test_concrete_actor_get_model_instance(actor_cls: type, mocker: Mock) -> None:
    """Verify get_model_instance creates the model with correct params."""
    actor = actor_cls("mock_model", model_params={"extra_model": "val"})
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model_instance = actor.get_model_instance()

    assert isinstance(model_instance, MockModel)
    expected_params = {"extra_model": "val", **actor_cls.MODEL_PARAMS}
    assert model_instance.init_kwargs == expected_params
