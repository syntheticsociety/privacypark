"""Registry for generator actors."""

from typing import ClassVar

import privacypark.generators.actor as actor  # noqa: PLR0402

from privacypark.core.registry import ModelRegistry, ProviderConfig


class GeneratorRegistry(ModelRegistry):
    """Registry for synthetic data generator actors."""

    _providers: ClassVar[dict[str, ProviderConfig]] = {
        "builtin": ProviderConfig(
            actor_class=actor.BuiltinActor,
            runtime_env={},
            num_gpus=0,
        ),
        "sdv": ProviderConfig(
            actor_class=actor.SDVActor,
            runtime_env={"pixi": {"env": "env-sdv"}},
            num_gpus=lambda model: 0.01 if model == "GaussianCopulaSynthesizer" else 0.1,
        ),
        "synthcity": ProviderConfig(
            actor_class=actor.SynthCityActor,
            runtime_env={"pixi": {"env": "env-synthcity"}},
            num_gpus=lambda model: 0.1 if model in ("pategan", "ctgan", "privbayes", "rtvae", "ddpm") else 1.
        ),
        "dpart": ProviderConfig(
            actor_class=actor.DPartActor,
            runtime_env={"pixi": {"env": "env-dpart"}},
            num_gpus=0,
        ),
        "rap": ProviderConfig(
            actor_class=actor.RAPActor,
            runtime_env={},
            num_gpus=1,
        ),
        "ctabgan": ProviderConfig(
            actor_class=actor.CTABGANActor,
            runtime_env={"pixi": {"env": "env-ctabgan"}},
            num_gpus=1,
        ),
        "privatepgm": ProviderConfig(
            actor_class=actor.PrivatePGMActor,
            runtime_env={"pixi": {"env": "env-privatepgm"}, "env_vars": {"JAX_PLATFORMS": "gpu"}},
            num_gpus=0.1,
        ),
        "tablediffusion": ProviderConfig(
            actor_class=actor.TableDiffusionActor,
            runtime_env={"pixi": {"env": "env-tablediffusion"}},
            num_gpus=1,
        ),
        "tabpfn": ProviderConfig(
            actor_class=actor.TabPFNActor,
            runtime_env={"pixi": {"env": "env-tabpfn"}},
            num_gpus=0.5,
        ),
    }
