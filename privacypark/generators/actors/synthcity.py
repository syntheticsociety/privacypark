"""SynthCity plugins."""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import register_provider


class SynthCityDataProtocol(Protocol):
    def dataframe(self) -> pd.DataFrame: ...


class SynthCityModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def generate(self, count: int, **kwargs: Any) -> SynthCityDataProtocol: ...


@register_provider(
    "synthcity",
    pixi_env="env-synthcity",
    nominal_encoder="passthrough",
    continuous_encoder="minmax",
    num_gpus=lambda model: 0.1 if model in ("pategan", "ctgan", "privbayes", "rtvae", "ddpm") else 1.0,
)
class SynthCityActor(AbstractActor[SynthCityModelProtocol]):
    """Run SynthCity plugins."""

    def _get_model_cls(self, model_name: str) -> type[SynthCityModelProtocol]:
        from synthcity.plugins import Plugins

        return Plugins().get_type(model_name)

    def get_model_instance(self, **kwargs: Any) -> SynthCityModelProtocol:
        if self._model_name == "pategan" and self._model_params.get("delta") is not None:
            self._log_warning(
                "PATEGAN ignores delta=%s and calculates it from the training data.", self._model_params["delta"]
            )
        return super().get_model_instance(**kwargs)

    def generate_data(self, model: SynthCityModelProtocol, count: int) -> pd.DataFrame:
        self._log_debug("Generating %d samples with parameters %s", count, self._gen_params)
        df = model.generate(count, **self._gen_params).dataframe()

        if df.shape[0] == 0:
            raise ValueError(f"Generated DataFrame is empty but expected {count} rows.")

        if df.shape[0] != count:
            self._log_warning("Generated DataFrame has %d rows, but expected %d.", df.shape[0], count)
        return df
