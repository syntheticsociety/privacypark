from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock

import pandas as pd
import pytest

import privacypark.generators.actor as actor_module

from privacypark.generators.actor import AbstractActor, ModelNotFoundError, ModelProtocol


ACTOR_CLASSES = [
    actor_cls.__ray_actor_class__
    for actor_cls in [
        actor_module.BuiltinActor,
        actor_module.SDVActor,
        actor_module.SynthCityActor,
        actor_module.DPartActor,
        actor_module.RAPActor,
        actor_module.CTABGANActor,
        actor_module.PrivatePGMActor,
        actor_module.TableDiffusionActor,
    ]
]


class MockModel(ModelProtocol):
    def __init__(self, **kwargs: any) -> None:
        self.init_kwargs = kwargs

    def fit(self, data: pd.DataFrame, **kwargs: any) -> "MockModel":
        return self

    def sample(self, count: int, **kwargs: any) -> pd.DataFrame:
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


@pytest.fixture
def sample_csv_string(sample_dataframe: pd.DataFrame) -> str:
    return sample_dataframe.to_csv(index=False)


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


def test_abstract_actor_fit_and_generate_csv_string(
    sample_csv_string: str, sample_dataframe: pd.DataFrame, mocker: Mock
) -> None:
    """Verify fit_and_generate_csv_string works correctly."""
    actor = ConcreteTestActor("mock_model")
    dummy_synth_df = pd.DataFrame({"synth_col": [4, 5]})
    mock_fit_gen = mocker.patch.object(actor, "fit_and_generate", return_value=dummy_synth_df)

    result = actor.fit_and_generate_csv_string(sample_csv_string, 10)

    pd.testing.assert_frame_equal(mock_fit_gen.call_args[0][0], sample_dataframe)
    assert mock_fit_gen.call_args[0][1] == 10
    assert mock_fit_gen.call_args[1] == {"_random_seed_offset": 0}
    assert result == dummy_synth_df.to_csv(index=False)


@pytest.mark.parametrize("actor_cls", ACTOR_CLASSES)
def test_concrete_actor_get_model_instance(actor_cls: type, mocker: Mock) -> None:
    """Verify get_model_instance creates the model with correct params."""
    actor = actor_cls("mock_model", model_params={"extra_model": "val"})
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model_instance = actor.get_model_instance()

    assert isinstance(model_instance, MockModel)
    expected_params = {"extra_model": "val", **actor_cls.MODEL_PARAMS}
    assert model_instance.init_kwargs == expected_params
