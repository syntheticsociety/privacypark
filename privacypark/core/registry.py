"""Registry pattern implementation for privacypark."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from ray.actor import ActorClass

from privacypark.core.exceptions import ModelClassFormatError, ProviderNotFoundError
from privacypark.datatypes import Generator


@dataclass(frozen=True)
class ProviderConfig:
    """Immutable configuration for a provider actor."""

    actor_class: ActorClass
    runtime_env: dict[str, Any]
    num_cpus: float | Callable[[str], float] = 1.0  # Default to one CPU
    num_gpus: float | Callable[[str], float] = 0.0  # Default to CPU-only


class ModelRegistry:
    """Registry for models and their providers."""

    _providers: ClassVar[dict[str, ProviderConfig]] = {}

    @classmethod
    def _resolve_provider_config(cls, provider: str, model: str) -> ProviderConfig:
        config = cls._providers[provider]

        num_gpus = config.num_gpus(model) if callable(config.num_gpus) else config.num_gpus
        num_cpus = config.num_cpus(model) if callable(config.num_cpus) else config.num_cpus
        return ProviderConfig(
            actor_class=config.actor_class,
            runtime_env=config.runtime_env,
            num_cpus=num_cpus,
            num_gpus=num_gpus,
        )

    @classmethod
    def get_model(cls, name: str, **kwargs: dict) -> ActorClass:
        """Get a model by name, with optional parameters."""

        match name.split(":", 1):
            case [provider, model] if provider in cls._providers:
                p = cls._resolve_provider_config(provider, model)
                return p.actor_class.options(runtime_env=p.runtime_env, num_gpus=p.num_gpus).remote(
                    model, **(kwargs or {})
                )
            case [provider, _]:
                raise ProviderNotFoundError(provider, list(cls._providers.keys()))
            case _:
                raise ModelClassFormatError(name)

    @classmethod
    def get_model_from_config(cls, g: Generator) -> ActorClass:
        """Get a model from a Generator configuration."""
        return cls.get_model(
            g.model,
            model_params=g.model_params,
            fit_params=g.fit_params,
            gen_params=g.gen_params,
        )

    @classmethod
    def get_class_name_from_config(cls, g: Generator) -> str:
        """Get the class name of a model from a Generator configuration."""
        match g.model.split(":", 1):
            case [provider, model] if provider in cls._providers:
                p = cls._resolve_provider_config(provider, model)
                return p.actor_class.__ray_metadata__.class_name
            case [provider, _]:
                raise ProviderNotFoundError(provider, list(cls._providers.keys()))
            case _:
                raise ModelClassFormatError(g.model)
