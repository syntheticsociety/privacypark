"""Tests for the core registry module."""

from unittest.mock import Mock

import pytest

from pytest_mock import MockerFixture

from privacypark.core.exceptions import ModelClassFormatError, ProviderNotFoundError
from privacypark.core.registry import ModelRegistry, Registry
from privacypark.datatypes import Generator


class TestRegistry:
    """Tests for the base Registry class."""

    @pytest.fixture(autouse=True)
    def _clear_registry(self, mocker: MockerFixture) -> None:
        """Auto-clear registry for each test."""
        mocker.patch.object(Registry, "_registry", {})

    def test_register_and_get(self) -> None:
        """Test registering and retrieving components."""
        Registry.register("test", str)
        assert Registry.get("test") is str

        with pytest.raises(KeyError):
            Registry.get("unknown")

    def test_list(self) -> None:
        """Test listing registered components."""
        Registry.register("comp1", str)
        Registry.register("comp2", int)

        assert set(Registry.list()) == {"comp1", "comp2"}


class TestModelRegistry:
    """Tests for the ModelRegistry class."""

    @pytest.fixture(autouse=True)
    def _clear_model_registry(self, mocker: MockerFixture) -> None:
        """Auto-clear model registry for each test."""
        mocker.patch.object(ModelRegistry, "_providers", {})
        mocker.patch.object(ModelRegistry, "_model_options", {})

    @pytest.fixture
    def mock_actor(self) -> Mock:
        """Create a mock actor."""
        actor = Mock()
        actor.options.return_value = actor
        actor.remote.side_effect = lambda model, **kwargs: f"MockActor({model})"
        return actor

    def test_register_provider(self, mock_actor: Mock) -> None:
        """Test registering and retrieving providers."""
        other_actor = Mock()
        other_actor.options.return_value = other_actor
        other_actor.remote.side_effect = lambda model, **kwargs: f"OtherActor({model})"

        ModelRegistry.register_provider("mock", mock_actor)
        ModelRegistry.register_provider("other", other_actor)

        assert ModelRegistry.get_model("mock:model1") == "MockActor(model1)"
        assert ModelRegistry.get_model("other:model2") == "OtherActor(model2)"

        with pytest.raises(ModelClassFormatError, match="'provider:model', but received: invalid"):
            ModelRegistry.get_model("invalid")

        with pytest.raises(ProviderNotFoundError, match="Provider not found: unknown"):
            ModelRegistry.get_model("unknown:model")

    def test_model_options(self, mock_actor: Mock) -> None:
        """Test model options functionality."""
        mock_actor.remote.return_value = "MockActor(special)"

        ModelRegistry.register_provider("mock", mock_actor)
        ModelRegistry.register_model_options("mock:special", {"num_gpus": 0.5})

        model = ModelRegistry.get_model("mock:special")

        assert model == "MockActor(special)"
        mock_actor.options.assert_called_once_with(runtime_env={}, num_gpus=0.5)

    def test_get_model_from_config(self, mock_actor: Mock) -> None:
        """Test creating a model from a Generator config."""
        mock_actor.remote.return_value = "MockActor(test_model)"
        ModelRegistry.register_provider("mock", mock_actor)

        generator = Generator(
            model="mock:test_model",
            runtime_env={"env": "test"},
            model_params={"param1": "value1"},
            fit_params={"fit1": "value2"},
            gen_params={"gen1": "value3"},
        )

        model = ModelRegistry.get_model_from_config(generator)

        assert model == "MockActor(test_model)"
        mock_actor.options.assert_called_once_with(runtime_env={"env": "test"})
        mock_actor.remote.assert_called_once_with(
            "test_model",
            model_params={"param1": "value1"},
            fit_params={"fit1": "value2"},
            gen_params={"gen1": "value3"},
        )
