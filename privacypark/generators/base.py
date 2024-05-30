from .builtin import BuiltinActor
from .sdv import SDVActor
from .synthcity_wrapper import SynthCityActor
from .rap import RAPActor


class Provider:
    _providers = {  # noqa: RUF012
        "builtin": lambda model, **kwargs: BuiltinActor.remote(model, **kwargs),
        "sdv": lambda model, **kwargs: SDVActor.remote(model, **kwargs),
        "synthcity": lambda model, **kwargs: SynthCityActor.remote(model, **kwargs),
        "rap": lambda model, **kwargs: RAPActor.remote(model, **kwargs),
    }

    @classmethod
    def get_model(cls, name, **kwargs):
        # check only one single ":" in name
        if name.count(":") != 1:
            raise ValueError(
                f"Model name must be in the format 'provider:model', but received: {name}"
            )

        provider, model = name.split(":", 1)
        if provider in cls._providers:
            return cls._providers[provider](model, **(kwargs or {}))

        raise KeyError(
            f"Provider not defined: {provider}. The available providers are: {list(cls._providers.keys())}"
        )
