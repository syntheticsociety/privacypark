"""Registry for generator providers and subprocess metadata."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar

from privacypark.core.exceptions import ModelClassFormatError, ProviderNotFoundError


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from privacypark.datatypes import ContinuousEncoderType, Generator, NominalEncoderType


@dataclass(frozen=True)
class ProviderConfig:
    """Immutable configuration for a generator provider."""

    actor_class_name: str
    # When pixi_env is None, the worker runs with the orchestrator's own interpreter, inheriting its environment.
    # CUDA is only available when the orchestrator itself runs in a GPU environment (pixi run -e default-gpu ...).
    pixi_env: str | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    nominal_encoder: NominalEncoderType = "OrdinalEncoder"
    continuous_encoder: ContinuousEncoderType = "minmax"
    num_cpus: float | Callable[[str], float] = 1.0
    num_gpus: float | Callable[[str], float] = 0.0
    # Providers that can run without CUDA run on CPU when the machine has no GPUs
    gpu_optional: bool = True


class GeneratorRegistry:
    """Registry for synthetic data generator subprocess metadata."""

    _providers: ClassVar[dict[str, ProviderConfig]] = {
        "builtin": ProviderConfig(
            actor_class_name="BuiltinActor",
            nominal_encoder="passthrough",
            continuous_encoder="passthrough",
        ),
        "sdv": ProviderConfig(
            actor_class_name="SDVActor",
            pixi_env="env-sdv",
            nominal_encoder="passthrough",
            continuous_encoder="minmax",
            num_gpus=lambda model: 0.01 if model == "GaussianCopulaSynthesizer" else 0.1,
        ),
        "synthcity": ProviderConfig(
            actor_class_name="SynthCityActor",
            pixi_env="env-synthcity",
            nominal_encoder="passthrough",
            continuous_encoder="minmax",
            num_gpus=lambda model: 0.1 if model in ("pategan", "ctgan", "privbayes", "rtvae", "ddpm") else 1.0,
        ),
        "dpart": ProviderConfig(
            actor_class_name="DPartActor",
            pixi_env="env-dpart",
            nominal_encoder="OrdinalEncoder",
            continuous_encoder="minmax",
        ),
        "rap": ProviderConfig(
            actor_class_name="RAPActor",
            nominal_encoder="OrdinalEncoder",
            continuous_encoder="kbin",
            num_gpus=1.0,
            gpu_optional=False,
        ),
        "ctabgan": ProviderConfig(
            actor_class_name="CTABGANActor",
            pixi_env="env-ctabgan",
            nominal_encoder="OrdinalEncoder",
            continuous_encoder="minmax",
            num_gpus=1.0,
        ),
        "privatepgm": ProviderConfig(
            actor_class_name="PrivatePGMActor",
            pixi_env="env-privatepgm",
            env_vars={"JAX_PLATFORMS": "gpu"},
            nominal_encoder="OrdinalEncoder",
            continuous_encoder="kbin",
            num_gpus=0.1,
            gpu_optional=False,
        ),
        "tablediffusion": ProviderConfig(
            actor_class_name="TableDiffusionActor",
            pixi_env="env-tablediffusion",
            nominal_encoder="OneHotEncoder",
            continuous_encoder="minmax",
            num_gpus=1.0,
        ),
        "tabpfn": ProviderConfig(
            actor_class_name="TabPFNActor",
            pixi_env="env-tabpfn",
            nominal_encoder="OrdinalEncoder",
            continuous_encoder="minmax",
            num_gpus=0.5,
        ),
    }

    @staticmethod
    def _resolve_amount(value: float | Callable[[str], float], model: str) -> float:
        return value(model) if callable(value) else value

    @classmethod
    def _resolve_provider_config(cls, provider: str, model: str) -> ProviderConfig:
        config = cls._providers[provider]
        return replace(
            config,
            num_cpus=cls._resolve_amount(config.num_cpus, model),
            num_gpus=cls._resolve_amount(config.num_gpus, model),
            env_vars=dict(config.env_vars),
        )

    @classmethod
    def resolve_provider(cls, name: str) -> tuple[ProviderConfig, str]:
        match name.split(":", 1):
            case [provider, model] if provider in cls._providers:
                return cls._resolve_provider_config(provider, model), model
            case [provider, _]:
                raise ProviderNotFoundError(provider, list(cls._providers.keys()))
            case _:
                raise ModelClassFormatError(name)

    @classmethod
    def resolve_config(cls, generator: Generator) -> tuple[ProviderConfig, str]:
        return cls.resolve_provider(generator.model)

    @classmethod
    def iter_pixi_envs(cls, generators: Iterable[Generator]) -> list[str]:
        envs = {cls.resolve_config(g)[0].pixi_env for g in generators}
        return sorted(env for env in envs if env)
