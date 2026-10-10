from __future__ import annotations

from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.synthyverse import GENERATOR_NAMES, SynthyverseActor


def test_an_empty_discrete_override_stays_empty() -> None:
    actor = SynthyverseActor("univariate")
    model = Mock()
    data = pd.DataFrame({"category": ["a", "b"], "value": [1.0, 2.0]})
    actor.prepare_data(data)

    actor.fit(model, data, discrete_features=[])

    model.fit.assert_called_once_with(data, discrete_features=[])


@pytest.mark.parametrize("name", ["tabddpm", "tabsyn"])
def test_unconditional_models_default_target_to_none(name: str, mocker: Mock) -> None:
    actor = SynthyverseActor(name, seed=7)
    data = actor.prepare_data(pd.DataFrame({"value": [1.0, 2.0]}))
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(data)

    model_cls.assert_called_once_with(name, target_column=None, random_state=7)


def test_explicit_none_target_preserved(mocker: Mock) -> None:
    actor = SynthyverseActor("tabddpm", seed=7)
    data = actor.prepare_data(pd.DataFrame({"value": [1.0, 2.0]}))
    resolve_column = mocker.patch.object(actor, "_resolve_column")
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(data, target_column=None)

    resolve_column.assert_not_called()
    model_cls.assert_called_once_with("tabddpm", target_column=None, random_state=7)


@pytest.mark.parametrize("name", ["smote", "tabddpm", "tabsyn"])
def test_configured_columns_follow_safe_names(name: str, mocker: Mock) -> None:
    actor = SynthyverseActor(name, seed=7)
    data = pd.DataFrame({"passthrough__target name": ["a", "b"], "passthrough_extra__x": [1.0, 2.0]})
    prepared = actor.prepare_data(data)
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(prepared, target_column="target name")

    model_cls.assert_called_once_with(name, target_column="passthrough__target_name", random_state=7)


@pytest.mark.parametrize("name", sorted(GENERATOR_NAMES - {"tabddpm", "tabsyn"}))
def test_other_models_do_not_receive_target(name: str, mocker: Mock) -> None:
    actor = SynthyverseActor(name, seed=7)
    data = actor.prepare_data(pd.DataFrame({"value": [1.0, 2.0]}))
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(data)

    assert "target_column" not in model_cls.call_args.kwargs
    assert model_cls.call_args.kwargs["random_state"] == 7


@pytest.mark.parametrize("name", ["ctgan", "tvae"])
def test_neural_models_request_a_gpu(name: str) -> None:
    from privacypark.generators.registry import GeneratorRegistry

    config, _ = GeneratorRegistry.resolve_provider(f"synthyverse:{name}")

    assert config.num_gpus == 1.0


@pytest.mark.parametrize("name", ["tabsyn"])
def test_constant_continuous_columns_are_rejected(name) -> None:
    actor = SynthyverseActor(name)
    model = Mock()
    data = actor.prepare_data(pd.DataFrame({"ordinal__level": [1.0, 2.0], "passthrough_extra__x": [1, 1]}))

    with pytest.raises(ValueError, match=f"{name} requires at least one varying continuous column"):
        actor.fit(model, data, discrete_features=["ordinal__level"])

    model.fit.assert_not_called()
