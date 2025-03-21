from dataclasses import dataclass
from typing import ClassVar

from .actor import (
    AbstractActor,
    BuiltinActor,
    CTABGANActor,
    DPartActor,
    PrivatePGMActor,
    RAPActor,
    SDVActor,
    SynthCityActor,
)


@dataclass
class GeneratorConfig:
    name: str
    model: str  # format = "provider:model"
    model_params: dict
    fit_params: dict
    gen_params: dict
    runtime_env: dict


class Provider:
    _providers: ClassVar[dict] = {
        "builtin": BuiltinActor,
        "sdv": SDVActor,
        "synthcity": SynthCityActor,
        "rap": RAPActor,
        "dpart": DPartActor,
        "privatepgm": PrivatePGMActor,
        "ctabgan": CTABGANActor,
    }

    # Model-specific options dictionary
    _model_options: ClassVar[dict] = {
        "synthcity:great": {"num_gpus": 1},
        "synthcity:pategan": {"num_gpus": 0.1},
        "synthcity:ctgan": {"num_gpus": 0.1},
        "synthcity:privbayes": {"num_gpus": 0.1},
        "synthcity:rtvae": {"num_gpus": 0.1},

        "sdv:CTGANSynthesizer": {"num_gpus": 0.1},
        "sdv:TVAESynthesizer": {"num_gpus": 0.1},
        "sdv:GaussianCopulaSynthesizer": {"num_gpus": 0.01},
    }

    @classmethod
    def get_model(cls, name, *, runtime_env, **kwargs) -> AbstractActor:
        # check only one single ":" in name
        if name.count(":") != 1:
            msg = f"Model name must be in the format 'provider:model', but received: {name}"
            raise ValueError(msg)

        provider, model = name.split(":", 1)
        if provider in cls._providers:
            options = {} if runtime_env is None else {"runtime_env": runtime_env}
            options.update(cls._model_options.get(name, {}))
            return cls._providers[provider].options(**options).remote(model, **(kwargs or {}))

        msg = f"Provider not defined: {provider}. The available providers are: {list(cls._providers.keys())}"
        raise KeyError(msg)

    @classmethod
    def get_model_from_config(cls, g: GeneratorConfig) -> AbstractActor:
        return cls.get_model(
            g.model,
            runtime_env=g.runtime_env,
            model_params=g.model_params,
            fit_params=g.fit_params,
            gen_params=g.gen_params,
        )
