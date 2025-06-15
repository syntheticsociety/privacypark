"""Registry for generator actors."""

from typing import ClassVar

import privacypark.generators.actor as actor  # noqa: PLR0402

from privacypark.core.registry import ModelRegistry


class GeneratorRegistry(ModelRegistry):
    """Registry for synthetic data generator actors."""

    _providers: ClassVar = {
        "builtin": actor.BuiltinActor,
        "sdv": actor.SDVActor,
        "synthcity": actor.SynthCityActor,
        "dpart": actor.DPartActor,
        "rap": actor.RAPActor,
        "ctabgan": actor.CTABGANActor,
        "privatepgm": actor.PrivatePGMActor,
        "tablediffusion": actor.TableDiffusionActor,
        "tabpfn": actor.TabPFNActor,
    }

    # Model-specific options dictionary
    # Use only for models that override the default options
    _model_options: ClassVar = {
        "synthcity:great": {"num_gpus": 1},
        "synthcity:pategan": {"num_gpus": 0.1},
        "synthcity:ctgan": {"num_gpus": 0.1},
        "synthcity:privbayes": {"num_gpus": 0.1},
        "synthcity:rtvae": {"num_gpus": 0.1},
        "synthcity:ddpm": {"num_gpus": 0.1},
        "sdv:CTGANSynthesizer": {"num_gpus": 0.1},
        "sdv:TVAESynthesizer": {"num_gpus": 0.1},
        "sdv:GaussianCopulaSynthesizer": {"num_gpus": 0.01},
        "privatepgm:aim": {"num_gpus": 0.1},
        "privatepgm:mst": {"num_gpus": 0.1},
    }
