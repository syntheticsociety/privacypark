from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.synthyverse import SynthyverseActor


def test_an_empty_discrete_override_stays_empty() -> None:
    actor = SynthyverseActor("univariate")
    model = Mock()
    data = pd.DataFrame({"category": ["a", "b"], "value": [1.0, 2.0]})
    actor.prepare_data(data)

    actor.fit(model, data, discrete_features=[])

    model.fit.assert_called_once_with(data, discrete_features=[])


def test_configured_columns_follow_safe_names(mocker: Mock) -> None:
    actor = SynthyverseActor("smote", seed=7)
    data = pd.DataFrame({"passthrough__target name": ["a", "b"], "passthrough_extra__x": [1.0, 2.0]})
    prepared = actor.prepare_data(data)
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(prepared, target_column="target name")

    model_cls.assert_called_once_with("smote", target_column="passthrough__target_name", random_state=7)


@pytest.mark.parametrize("name", ["ctgan", "tvae"])
def test_neural_models_request_a_gpu(name: str) -> None:
    from privacypark.generators.registry import GeneratorRegistry

    config, _ = GeneratorRegistry.resolve_provider(f"synthyverse:{name}")

    assert config.num_gpus == 1.0
