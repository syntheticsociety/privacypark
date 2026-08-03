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

    def seed_model(self, model: RAPModelProtocol, seed: int) -> None:
        model.seed = seed

    def generate(self, model: RAPModelProtocol, count: int, **gen_params: Any) -> pd.DataFrame:
        return model.generate(count, **gen_params)
