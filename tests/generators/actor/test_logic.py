from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark import utils
from privacypark.core.exceptions import ModelNotFoundError, UnknownParameterError
from privacypark.generators.actors.base import AbstractActor, ModelProtocol

from .helpers import MockModel


class PassthroughActor(AbstractActor[ModelProtocol]):
    """Actor that simply forwards parameters to the model as-is."""

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        if model_name == "mock_model":
            return MockModel
        raise ModelNotFoundError(model_name)


class RestrictedActor(PassthroughActor):
    """Actor declaring its accepted params as keyword-only arguments."""

    def build_model(self, data: pd.DataFrame, *, depth: int = 2) -> ModelProtocol:
        return super().build_model(data, depth=depth)

    def fit(self, model: ModelProtocol, data: pd.DataFrame, *, eps: float | None = None, delta: float = 1e-5) -> None:
        model.fit(data, eps=eps, delta=delta)

    def generate(self, model: ModelProtocol, count: int, *, temperature: float = 1.0) -> pd.DataFrame:
        return model.sample(count, temperature=temperature)

    def seed_model(self, model: ModelProtocol, seed: int) -> None:
        model.applied_seed = seed  # type: ignore[attr-defined]


@pytest.fixture
def sample_csv_path(tmp_path: Path, sample_dataframe: pd.DataFrame) -> Path:
    path = tmp_path / "test_data.csv"
    sample_dataframe.to_csv(path, index=False)
    return path


def test_abstract_actor_init_params() -> None:
    """Verify parameters are stored correctly during initialization."""
    actor = PassthroughActor(
        "mock_model",
        model_params={"model_p1": 1},
        fit_params={"fit_p1": 2},
        gen_params={"gen_p1": 3},
    )

    assert actor._model_name == "mock_model"
    assert actor._model_params == {"model_p1": 1}
    assert actor._fit_params == {"fit_p1": 2}
    assert actor._gen_params == {"gen_p1": 3}


def test_abstract_actor_get_model_instance() -> None:
    """Verify get_model_instance creates the model with the configured params."""
    actor = PassthroughActor("mock_model", model_params={"extra_model": "val"})
    model_instance = actor.get_model_instance()

    assert isinstance(model_instance, MockModel)
    assert model_instance.init_kwargs == {"extra_model": "val"}


def test_abstract_actor_fit_model(sample_dataframe: pd.DataFrame) -> None:
    """Verify fit_model builds the model and calls model.fit with the fit params."""
    actor = PassthroughActor("mock_model", model_params={"extra_model": "val"}, fit_params={"extra_fit": "val"})

    model = actor.fit_model(sample_dataframe)

    assert isinstance(model, MockModel)
    assert model.init_kwargs == {"extra_model": "val"}
    assert model.fit_kwargs == {"extra_fit": "val"}


def test_abstract_actor_generate_data(mocker: Mock) -> None:
    """Verify generate_data calls model.sample with correct count and params."""
    actor = PassthroughActor("mock_model", gen_params={"extra_gen": "val"})
    mock_model = Mock(spec=MockModel)
    mock_model.sample.return_value = pd.DataFrame({"a": range(100)})

    actor.generate_data(mock_model, 100)

    mock_model.sample.assert_called_once_with(100, extra_gen="val")


def test_keyword_only_hook_params_apply_signature_defaults(sample_dataframe: pd.DataFrame) -> None:
    """Verify configured params override signature defaults, which fill in the rest."""
    actor = RestrictedActor("mock_model", fit_params={"eps": 2.0})

    model = actor.fit_model(sample_dataframe)

    assert model.init_kwargs == {"depth": 2}
    assert model.fit_kwargs == {"eps": 2.0, "delta": 1e-5}


@pytest.mark.parametrize(
    ("section", "params", "hook"),
    [
        ("model_params", {"depht": 3}, "build_model"),
        ("fit_params", {"epss": 1.0}, "fit"),
        ("gen_params", {"temp": 0.5}, "generate"),
    ],
)
def test_unknown_params_are_rejected_at_construction(section: str, params: dict, hook: str) -> None:
    """Verify a typo in a params section raises before any model work happens."""
    with pytest.raises(UnknownParameterError, match=f"Unknown {section}.*RestrictedActor.{hook}"):
        RestrictedActor("mock_model", **{section: params})


def test_passthrough_hooks_accept_any_params() -> None:
    """Verify hooks with a **kwargs catch-all accept arbitrary params."""
    actor = PassthroughActor("mock_model", model_params={"anything": 1}, fit_params={"goes": 2}, gen_params={"in": 3})

    assert actor._model_params == {"anything": 1}


def test_explicit_seed_is_passed_to_seed_model(sample_dataframe: pd.DataFrame) -> None:
    """Verify the seed given at construction reaches the seed_model hook."""
    actor = RestrictedActor("mock_model", seed=42)

    model = actor.fit_model(sample_dataframe)

    assert model.applied_seed == 42


def test_seed_falls_back_to_global_default(sample_dataframe: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the process-wide seed is used when no explicit seed is given."""
    monkeypatch.setattr(utils.random, "RANDOM_SEED", 7)
    actor = RestrictedActor("mock_model")

    model = actor.fit_model(sample_dataframe)

    assert model.applied_seed == 7


def test_no_seed_skips_seed_model(sample_dataframe: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify seed_model is not called when neither an explicit nor a global seed is set."""
    monkeypatch.setattr(utils.random, "RANDOM_SEED", None)
    actor = RestrictedActor("mock_model")

    model = actor.fit_model(sample_dataframe)

    assert not hasattr(model, "applied_seed")


def test_abstract_actor_fit_and_generate_df(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    """Verify fit_and_generate calls fit and generate with df input."""
    actor = PassthroughActor("mock_model")
    mock_model = Mock(spec=MockModel)
    mocker.patch.object(actor, "fit_model", return_value=mock_model)
    mock_generate = mocker.patch.object(actor, "generate_data")

    actor.fit_and_generate(sample_dataframe, 50)

    mock_generate.assert_called_once_with(mock_model, 50)


def test_abstract_actor_fit_and_generate_path(
    sample_csv_path: Path, sample_dataframe: pd.DataFrame, mocker: Mock
) -> None:
    """Verify fit_and_generate calls fit and generate with path input."""
    actor = PassthroughActor("mock_model")
    mock_model = Mock(spec=MockModel)
    mock_fit = mocker.patch.object(actor, "fit_model", return_value=mock_model)
    mock_generate = mocker.patch.object(actor, "generate_data")

    actor.fit_and_generate(sample_csv_path, 50)

    pd.testing.assert_frame_equal(mock_fit.call_args[0][0], sample_dataframe)
    mock_generate.assert_called_once_with(mock_model, 50)


def test_abstract_actor_fit_and_generate_default_count(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    """Verify fit_and_generate uses data shape[0] as default count."""
    actor = PassthroughActor("mock_model")
    mock_model = Mock(spec=MockModel)
    mocker.patch.object(actor, "fit_model", return_value=mock_model)
    mock_generate = mocker.patch.object(actor, "generate_data")

    actor.fit_and_generate(sample_dataframe)

    mock_generate.assert_called_once_with(mock_model, len(sample_dataframe))
