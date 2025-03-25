"""Tests for the core registry module."""

from typing import ClassVar

import pytest

from privacypark.core.exceptions import ModelClassFormatError, ProviderNotFoundError
from privacypark.core.registry import ModelRegistry, Registry
from privacypark.datatypes import Generator


class TestRegistry:
    """Tests for the base Registry class."""

    def test_register_and_get(self):
        """Test registering and retrieving components."""

        # Create a fresh registry for this test
        class TestRegistry(Registry):
            _registry: ClassVar = {}

        # Register a component
        TestRegistry.register("test", str)
        assert TestRegistry.get("test") is str

        # Raises KeyError for unknown component
        with pytest.raises(KeyError):
            TestRegistry.get("unknown")

    def test_list(self):
        """Test listing registered components."""

        class TestRegistry(Registry):
            _registry = {}

        TestRegistry.register("comp1", str)
        TestRegistry.register("comp2", int)

        assert set(TestRegistry.list()) == {"comp1", "comp2"}


class TestModelRegistry:
    """Tests for the ModelRegistry class."""

    def test_register_provider(self):
        """Test registering and retrieving providers."""

        # Create a fresh registry for this test
        class TestModelRegistry(ModelRegistry):
            _providers: ClassVar = {}
            _model_options: ClassVar = {}

        # Mock classes for testing
        class MockActor:
            @classmethod
            def options(cls, **kwargs):
                return cls

            @classmethod
            def remote(cls, model_name, **kwargs):
                return f"MockActor({model_name})"

        class OtherActor:
            @classmethod
            def options(cls, **kwargs):
                return cls

            @classmethod
            def remote(cls, model_name, **kwargs):
                return f"OtherActor({model_name})"

        # Register providers
        TestModelRegistry.register_provider("mock", MockActor)
        TestModelRegistry.register_provider("other", OtherActor)

        # Test retrieving models
        model1 = TestModelRegistry.get_model("mock:model1")
        assert model1 == "MockActor(model1)"

        model2 = TestModelRegistry.get_model("other:model2")
        assert model2 == "OtherActor(model2)"

        # Test error cases
        with pytest.raises(ModelClassFormatError, match="'provider:model', but received: invalid"):
            TestModelRegistry.get_model("invalid")

        with pytest.raises(ProviderNotFoundError, match="Provider not found: unknown"):
            TestModelRegistry.get_model("unknown:model")

    def test_model_options(self):
        """Test model options functionality."""

        # Create a fresh registry for this test
        class TestModelRegistry(ModelRegistry):
            _providers: ClassVar = {}
            _model_options: ClassVar = {}

        class MockActor:
            @classmethod
            def options(cls, **options):
                cls.last_options = options
                return cls

            @classmethod
            def remote(cls, model_name, **kwargs):
                return (model_name, cls.last_options)

        # Register provider and model options
        TestModelRegistry.register_provider("mock", MockActor)
        TestModelRegistry.register_model_options("mock:special", {"num_gpus": 0.5})

        # Test options are passed correctly
        model, options = TestModelRegistry.get_model("mock:special")
        assert model == "special"
        assert "num_gpus" in options
        assert options["num_gpus"] == 0.5

    def test_get_model_from_config(self):
        """Test creating a model from a Generator config."""

        # Create a fresh registry for this test
        class TestModelRegistry(ModelRegistry):
            _providers = {}
            _model_options = {}

        class MockActor:
            @classmethod
            def options(cls, **options):
                cls.last_options = options
                return cls

            @classmethod
            def remote(cls, model_name, **kwargs):
                return (model_name, cls.last_options, kwargs)

        # Register provider
        TestModelRegistry.register_provider("mock", MockActor)

        # Create a generator config
        generator = Generator(
            model="mock:test_model",
            runtime_env={"env": "test"},
            model_params={"param1": "value1"},
            fit_params={"fit1": "value2"},
            gen_params={"gen1": "value3"},
        )

        # Get model from config
        model, options, kwargs = TestModelRegistry.get_model_from_config(generator)

        # Check results
        assert model == "test_model"
        assert options.get("runtime_env") == {"env": "test"}
        assert kwargs.get("model_params") == {"param1": "value1"}
        assert kwargs.get("fit_params") == {"fit1": "value2"}
        assert kwargs.get("gen_params") == {"gen1": "value3"}
