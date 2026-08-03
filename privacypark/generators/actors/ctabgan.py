"""CTAB-GAN+ DP."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.ctabgan_utils import compute_sigma, infer_column_types
from privacypark.generators.registry import register_provider


class CTABGANModelProtocol(Protocol):
    target_delta: float
    sigma: float

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def sample(self, count: int) -> Any: ...


@register_provider(
    "ctabgan",
    pixi_env="env-ctabgan",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_gpus=1.0,
)
class CTABGANActor(AbstractActor[CTABGANModelProtocol]):
    """Run CTAB-GAN+ DP."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.ctab_gan_plus_dp import CTABGANSynthesizer

        return {"ctabganplusdp": CTABGANSynthesizer}

    def fit_model(self, data: pd.DataFrame) -> CTABGANModelProtocol:
        data = data.infer_objects()
        model = self.get_model_instance()
        model.target_delta = self._fit_params.get("delta", 1e-5)

        if "eps" in self._fit_params:
            model.sigma = compute_sigma(model, data, self._fit_params["eps"], model.target_delta)
        elif "sigma" in self._fit_params:
            model.sigma = self._fit_params["sigma"]
        else:
            raise ValueError("Either 'eps' or 'sigma' must be provided in fit_params.")

        if self._fit_params.get("infer_column_types", False):
            model.fit(data, **infer_column_types(data))
        else:
            model.fit(data, categorical=[], mixed={}, general=[], non_categorical=[])

        self._columns = data.columns
        return model

    def generate_data(self, model: CTABGANModelProtocol, count: int) -> pd.DataFrame:
        return pd.DataFrame(model.sample(count), columns=self._columns)
