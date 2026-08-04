"""CTAB-GAN+ DP."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators import ctabgan_utils
from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.ctabgan_utils import compute_sigma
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

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        return data.infer_objects()

    def build_model(self, data: pd.DataFrame, *, private: bool = True, **model_params: Any) -> CTABGANModelProtocol:
        self._private = private
        return super().build_model(data, private=private, **model_params)

    def fit(
        self,
        model: CTABGANModelProtocol,
        data: pd.DataFrame,
        *,
        eps: float | None = None,
        sigma: float | None = None,
        delta: float = 1e-5,
        infer_column_types: bool = False,
    ) -> None:
        if getattr(self, "_private", True):
            if eps is None:
                raise ValueError("'eps' must be provided in fit_params when CTAB-GAN+ DP uses private=True.")

            model.target_delta = delta
            model.sigma = compute_sigma(model, data, eps, delta)
        elif eps is not None or sigma is not None:
            raise ValueError(
                "'eps' and 'sigma' must not be provided in fit_params when CTAB-GAN+ DP uses private=False."
            )

        if infer_column_types:
            model.fit(data, **ctabgan_utils.infer_column_types(data))
        else:
            model.fit(data, categorical=[], mixed={}, general=[], non_categorical=[])

        self._columns = data.columns

    def generate(self, model: CTABGANModelProtocol, count: int) -> pd.DataFrame:
        return pd.DataFrame(model.sample(count), columns=self._columns)
