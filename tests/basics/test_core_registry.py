"""Tests for the core registry module."""

from unittest.mock import Mock

import pytest

from pytest_mock import MockerFixture

from privacypark.core.exceptions import ModelClassFormatError, ProviderNotFoundError
from privacypark.core.registry import ModelRegistry, ProviderConfig
from privacypark.datatypes import Generator


class TestModelRegistry:
    """Tests for the ModelRegistry class."""

    @pytest.fixture(autouse=True)
    def _setup_test_providers(self, mocker: MockerFixture) -> None:
        """Setup test providers for each test."""
        self.mock_actor = Mock()
        self.mock_actor.__ray_metadata__ = Mock(class_name="MockActor")
        self.mock_actor.options.return_value.remote.side_effect = lambda model, **kwargs: f"MockActor({model})"

        self.other_actor = Mock()
        self.other_actor.__ray_metadata__ = Mock(class_name="OtherActor")
        self.other_actor.options.return_value.remote.side_effect = lambda model, **kwargs: f"OtherActor({model})"

        # Patch the providers dict with test configs
        mocker.patch.object(
            ModelRegistry,
            "_providers",
            {
                "mock": ProviderConfig(
                    actor_class=self.mock_actor,
                    runtime_env={},
                    num_cpus=1.0,
                    num_gpus=0.0,
                ),
                "other": ProviderConfig(
                    actor_class=self.other_actor,
                    runtime_env={"pixi": {"env": "test-env"}},
                    num_cpus=2.0,
                    num_gpus=0.5,
                ),
            },
        )

    def test_get_model_with_static_resources(self) -> None:
        """Test getting a model with static CPU/GPU values."""
        result = ModelRegistry.get_model("mock:model1")
        assert result == "MockActor(model1)"
        self.mock_actor.options.assert_called_once_with(runtime_env={}, num_gpus=0.0)

    def test_get_model_with_pixi_env(self) -> None:
        """Test getting a model with pixi runtime environment."""
        result = ModelRegistry.get_model("other:model2")
        assert result == "OtherActor(model2)"
        self.other_actor.options.assert_called_once_with(runtime_env={"pixi": {"env": "test-env"}}, num_gpus=0.5)

    def test_get_model_invalid_format(self) -> None:
        """Test error on invalid model name format."""
        with pytest.raises(ModelClassFormatError):
            ModelRegistry.get_model("invalid")

    def test_get_model_unknown_provider(self) -> None:
        """Test error on unknown provider."""
        with pytest.raises(ProviderNotFoundError, match="Provider not found: unknown"):
            ModelRegistry.get_model("unknown:model")

    def test_get_model_from_config(self) -> None:
        """Test creating a model from a Generator config."""
        generator = Generator(
            model="mock:test_model",
            model_params={"param1": "value1"},
            fit_params={"fit1": "value2"},
            gen_params={"gen1": "value3"},
        )

        result = ModelRegistry.get_model_from_config(generator)

        assert result == "MockActor(test_model)"
        self.mock_actor.options.assert_called_once_with(runtime_env={}, num_gpus=0.0)
        self.mock_actor.options.return_value.remote.assert_called_once_with(
            "test_model",
            model_params={"param1": "value1"},
            fit_params={"fit1": "value2"},
            gen_params={"gen1": "value3"},
        )

    def test_get_class_name_from_config(self) -> None:
        """Test getting class name from Generator config."""
        generator = Generator(model="mock:test_model")
        class_name = ModelRegistry.get_class_name_from_config(generator)
        assert class_name == "MockActor"

    def test_callable_num_gpus(self, mocker: MockerFixture) -> None:
        """Test that callable num_gpus is resolved based on model name."""
        dynamic_actor = Mock()
        dynamic_actor.options.return_value.remote.side_effect = lambda model, **kwargs: f"Dynamic({model})"

        mocker.patch.object(
            ModelRegistry,
            "_providers",
            {
                "dynamic": ProviderConfig(
                    actor_class=dynamic_actor,
                    runtime_env={},
                    num_gpus=lambda model: 0.1 if model == "small" else 1.0,
                )
            },
        )

        ModelRegistry.get_model("dynamic:small")
        dynamic_actor.options.assert_called_with(runtime_env={}, num_gpus=0.1)

        dynamic_actor.reset_mock()
        ModelRegistry.get_model("dynamic:large")
        dynamic_actor.options.assert_called_with(runtime_env={}, num_gpus=1.0)
