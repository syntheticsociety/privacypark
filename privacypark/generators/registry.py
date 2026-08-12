"""Generator provider registry."""

from __future__ import annotations

import importlib
import pkgutil

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from privacypark.core.exceptions import CPUOnlyProviderError, ModelClassFormatError, ProviderNotFoundError


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from privacypark.datatypes import ContinuousEncoderType, Generator, NominalEncoderType
    from privacypark.generators.actors.base import AbstractActor


@dataclass(frozen=True)
class ProviderConfig:
    """Immutable configuration for a generator provider."""

    actor: type[AbstractActor[Any]]
    pixi_env: str | None = None
    cpu_pixi_env: str | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    deterministic_env_vars: dict[str, str] = field(default_factory=dict)  # applied only from settings.deterministic
    nominal_encoder: NominalEncoderType = "OrdinalEncoder"
    continuous_encoder: ContinuousEncoderType = "minmax"
    num_cpus: float | Callable[[str], float] = 1.0
    num_gpus: float | Callable[[str], float] = 0.0
    needs_bounds: bool = False
    needs_domain: bool = False

    def env_for(self, *, has_gpus: bool) -> str | None:
        """Return the pixi environment to run this provider in on this machine."""
        if callable(self.num_gpus):
            raise TypeError("env_for() needs a model-resolved config; resolve_provider() first.")
        if self.cpu_pixi_env is not None and (not has_gpus or self.num_gpus == 0):
            return self.cpu_pixi_env
        return self.pixi_env


class GeneratorRegistry:
    """Registry for synthetic data generator subprocess metadata."""

    _providers: ClassVar[dict[str, ProviderConfig]] = {}

    @classmethod
    def register(cls, provider: str, config: ProviderConfig) -> None:
        cls._providers[provider] = config

    @staticmethod
    def provider_names() -> list[str]:
        """Return provider module names without importing them."""
        from privacypark.generators import actors

        return sorted(
            module.name
            for module in pkgutil.iter_modules(actors.__path__)
            if module.name != "base" and not module.name.startswith("_")
        )

    @classmethod
    def provider_config(cls, provider: str) -> ProviderConfig:
        """Load and return one provider's configuration."""
        providers = cls.provider_names()
        if provider not in providers:
            raise ProviderNotFoundError(provider, providers)
        if provider not in cls._providers:
            importlib.import_module(f"privacypark.generators.actors.{provider}")
        if provider not in cls._providers:
            raise RuntimeError(f"Actor module '{provider}' did not register its provider.")
        return cls._providers[provider]

    @staticmethod
    def _resolve_amount(value: float | Callable[[str], float], model: str) -> float:
        return value(model) if callable(value) else value

    @classmethod
    def _resolve_provider_config(cls, provider: str, model: str) -> ProviderConfig:
        config = cls.provider_config(provider)
        return replace(
            config,
            num_cpus=cls._resolve_amount(config.num_cpus, model),
            num_gpus=cls._resolve_amount(config.num_gpus, model),
            env_vars=dict(config.env_vars),
            deterministic_env_vars=dict(config.deterministic_env_vars),
        )

    @classmethod
    def resolve_provider(cls, name: str) -> tuple[ProviderConfig, str]:
        match name.split(":", 1):
            case [provider, model]:
                return cls._resolve_provider_config(provider, model), model
            case _:
                raise ModelClassFormatError(name)

    @classmethod
    def resolve_config(cls, generator: Generator) -> tuple[ProviderConfig, str]:
        config, model = cls.resolve_provider(generator.model)
        if generator.num_gpus is None:
            return config, model
        if generator.num_gpus > 0 and config.num_gpus == 0:
            provider = generator.model.split(":", 1)[0]
            raise CPUOnlyProviderError(generator.name or generator.model, provider, generator.num_gpus)
        return replace(config, num_gpus=float(generator.num_gpus)), model

    @classmethod
    def iter_pixi_envs(cls, generators: Iterable[Generator], *, has_gpus: bool) -> list[str]:
        """Return the environments these generators will actually run in on this machine."""
        envs = {cls.resolve_config(g)[0].env_for(has_gpus=has_gpus) for g in generators}
        return sorted(env for env in envs if env)


ActorT = TypeVar("ActorT", bound=type)


def register_provider(provider: str, **metadata: Any) -> Callable[[ActorT], ActorT]:
    """Register an actor and its runtime metadata."""

    def decorator(actor: ActorT) -> ActorT:
        module_provider = actor.__module__.rsplit(".", 1)[-1]
        if module_provider != provider:
            raise ValueError(f"Provider '{provider}' must be defined in actors/{provider}.py.")
        config = ProviderConfig(actor=actor, **metadata)
        # Confirm that bound and domain methods exist if the provider declares it needs them, and vice versa
        for flag, method in (("needs_bounds", "set_bounds"), ("needs_domain", "set_domain")):
            if getattr(config, flag) != hasattr(actor, method):
                raise TypeError(f"{actor.__name__}: {flag} and {method}() must agree; declare both or neither.")
        GeneratorRegistry.register(provider, config)
        return actor

    return decorator
