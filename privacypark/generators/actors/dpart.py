"""DPart engines."""

from __future__ import annotations

import warnings

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import register_provider


class DPartModelProtocol(Protocol):
    bounds: dict[str, dict[str, Any]]

    def fit(self, data: pd.DataFrame) -> Any: ...
    def sample(self, count: int) -> pd.DataFrame: ...


@register_provider(
    "dpart",
    pixi_env="env-dpart",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    needs_bounds=True,
)
class DPartActor(AbstractActor[DPartModelProtocol]):
    """Run DPart models."""

    _bounds: dict[str, dict[str, Any]] | None = None

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from dpart.engines import DPsynthpop, Independent, PrivBayes

        return {"privbayes": PrivBayes, "independent": Independent, "dpsynthpop": DPsynthpop}

    def set_bounds(self, bounds: dict[str, dict[str, Any]]) -> None:
        self._bounds = bounds

    def fit_model(self, data: pd.DataFrame) -> DPartModelProtocol:
        model = self.build_model(data, **self._model_params, **self._fit_params)  # in case wrong params are passed
        if (seed := self.seed) is not None:
            self.seed_model(model, seed)

        if self._bounds:
            self._log_debug("Setting DP bounds: %s", self._bounds)
            model.bounds = self._bounds
            for column, bounds in self._bounds.items():
                if "categories" in bounds:
                    data[column] = data[column].astype("category")
                else:
                    data[column] = data[column].astype("float")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(data)
        return model

    def generate(self, model: DPartModelProtocol, count: int) -> pd.DataFrame:
        if not isinstance(count, int):
            raise TypeError(f"'count' must be an integer, but got {count!r} (type: {type(count).__name__}).")
        return model.sample(count)
