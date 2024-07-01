from dataclasses import dataclass
from typing import ClassVar

from .builtin import BuiltinActor
from .rap import RAPActor
from .sdv import SDVActor
from .synthcity import SynthCityActor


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
    }

    @classmethod
    def get_model(cls, name, *, runtime_env, **kwargs):
        # check only one single ":" in name
        if name.count(":") != 1:
            raise ValueError(
                f"Model name must be in the format 'provider:model', but received: {name}"
            )

        provider, model = name.split(":", 1)
        if provider in cls._providers:
            if runtime_env is None:
                return cls._providers[provider].remote(model, **(kwargs or {}))
            else:
                return cls._providers[provider].options(runtime_env=runtime_env).remote(model, **(kwargs or {}))

        raise KeyError(
            f"Provider not defined: {provider}. The available providers are: {list(cls._providers.keys())}"
        )
    
    @classmethod
    def get_model_from_config(cls, g: GeneratorConfig):
        return cls.get_model(g.model, runtime_env=g.runtime_env, model_params=g.model_params, fit_params=g.fit_params, gen_params=g.gen_params)

