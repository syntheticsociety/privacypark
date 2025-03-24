"""Registry pattern implementation for privacypark."""

from typing import ClassVar

from ray._private.worker import RemoteFunction0

from privacypark.core.exceptions import ModelClassFormatError, ProviderNotFoundError
from privacypark.datatypes import Generator
from privacypark.generators.actor import AbstractActor


class Registry:
    """Base class for registries of components."""

    _registry: ClassVar[dict[str, type]] = {}

    @classmethod
    def register(cls, name: str, component_class: type) -> None:
        """Register a component under the given name."""
        cls._registry[name] = component_class

    @classmethod
    def get(cls, name: str) -> type:
        """Get a component by name."""
        if name not in cls._registry:
            raise KeyError(f"Component not found: {name}")
        return cls._registry[name]

    @classmethod
    def list(cls) -> list[str]:
        """List all registered components."""
        return list(cls._registry.keys())


class ModelRegistry(Registry):
    """Registry for models and their providers."""

    _providers: ClassVar[dict[str, RemoteFunction0]] = {}
    _model_options: ClassVar[dict] = {}

    @classmethod
    def register_provider(cls, name: str, actor_class: RemoteFunction0) -> None:
        """Register a provider under the given name."""
        cls._providers[name] = actor_class

    @classmethod
    def register_model_options(cls, model_name: str, options: dict) -> None:
        """Register options for a specific model."""
        cls._model_options[model_name] = options

    @classmethod
    def get_model(cls, name: str, *, runtime_env=None, **kwargs):
        """Get a model by name, with optional runtime environment and parameters."""
        if name.count(":") != 1:
            raise ModelClassFormatError(name)

        provider, model = name.split(":", 1)
        if provider in cls._providers:
            options = {} if runtime_env is None else {"runtime_env": runtime_env}
            options.update(cls._model_options.get(name, {}))
            return cls._providers[provider].options(**options).remote(model, **(kwargs or {}))

        raise ProviderNotFoundError(provider, list(cls._providers.keys()))

    @classmethod
    def get_model_from_config(cls, g: Generator):
        """Get a model from a Generator configuration."""
        return cls.get_model(
            g.model,
            runtime_env=g.runtime_env,
            model_params=g.model_params,
            fit_params=g.fit_params,
            gen_params=g.gen_params,
        )
