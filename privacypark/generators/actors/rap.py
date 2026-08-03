"""RAP models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import register_provider


class RAPModelProtocol(Protocol):
    seed: int

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def generate(self, count: int, **kwargs: Any) -> pd.DataFrame: ...


@register_provider(
    "rap",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="kbin",
    num_gpus=1.0,
    gpu_optional=False,
)
class RAPActor(AbstractActor[RAPModelProtocol]):
    """Run RAP models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.rap import RAPModel, RAPSoftmaxModel

        return {"rap": RAPModel, "rapsoftmax": RAPSoftmaxModel}

    def get_model_instance(self, **kwargs: Any) -> RAPModelProtocol:
        from privacypark import utils

        model = super().get_model_instance(**kwargs)
        if utils.random.RANDOM_SEED is not None:
            model.seed = utils.random.RANDOM_SEED
        return model

    def generate_data(self, model: RAPModelProtocol, count: int) -> pd.DataFrame:
        self._log_debug("Generating %d samples with parameters %s", count, self._gen_params)
        return model.generate(count, **self._gen_params)
