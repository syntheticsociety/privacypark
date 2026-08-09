"""CTAB-GAN+."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators import ctabgan_utils
from privacypark.generators.actors.base import AbstractActor, reject_missing_values
from privacypark.generators.registry import register_provider


class CTABGANModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def sample(self, count: int) -> Any: ...


@register_provider(
    "ctabgan",
    pixi_env="env-ctabgan",
    cpu_pixi_env="env-ctabgan-cpu",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_gpus=1.0,
)
class CTABGANActor(AbstractActor[CTABGANModelProtocol]):
    """Run CTAB-GAN+."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.ctab_gan_plus import CTABGANSynthesizer

        return {"ctabganplus": CTABGANSynthesizer}

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        reject_missing_values(data, "CTAB-GAN+")
        return data.infer_objects()

    def fit(
        self,
        model: CTABGANModelProtocol,
        data: pd.DataFrame,
        *,
        infer_column_types: bool = False,
    ) -> None:
        if infer_column_types:
            model.fit(data, **ctabgan_utils.infer_column_types(data))
        else:
            model.fit(data, categorical=[], mixed={}, general=[], non_categorical=[])

        self._columns = data.columns

    def generate(self, model: CTABGANModelProtocol, count: int) -> pd.DataFrame:
        return pd.DataFrame(model.sample(count), columns=self._columns)
