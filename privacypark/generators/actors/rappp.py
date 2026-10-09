"""RAP++ models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import (
    DEFAULT_DELTA,
    AbstractActor,
    reject_missing_values,
    validate_privacy_budget,
)
from privacypark.generators.columns import identify_column_types
from privacypark.generators.registry import register_provider


class RAPppModelProtocol(Protocol):
    epsilon: float
    run_info: dict[str, Any]

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def sample(self, count: int) -> pd.DataFrame: ...


@register_provider(
    "rappp",
    pixi_env="env-rappp",
    cpu_pixi_env="env-rappp-cpu",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_gpus=1.0,
    env_vars={"TF_CPP_MIN_LOG_LEVEL": "3"},
)
class RAPppActor(AbstractActor[RAPppModelProtocol]):
    """Run RAP++."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.rappp import RAPppModel

        return {"rappp": RAPppModel}

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        reject_missing_values(data, "RAP++")
        return data

    def build_model(self, data: pd.DataFrame, **model_params: Any) -> RAPppModelProtocol:
        continuous, categorical = identify_column_types(data)
        model_params.setdefault("categorical_columns", [str(column) for column in categorical])
        model_params.setdefault("continuous_columns", [str(column) for column in continuous])
        model_params.setdefault("num_generated_points", max(1, len(data)))
        self._set_seed(model_params, "seed")
        return super().build_model(data, **model_params)

    def fit(
        self,
        model: RAPppModelProtocol,
        data: pd.DataFrame,
        *,
        epsilon: float | None = None,
        delta: float | None = None,
    ) -> None:
        epsilon = model.epsilon if epsilon is None else epsilon
        delta = DEFAULT_DELTA if delta is None else delta
        validate_privacy_budget(epsilon, delta)
        model.fit(data, epsilon=epsilon, delta=delta)
        self.run_metadata.update(model.run_info)
        self.run_metadata["epsilon"] = epsilon

    def generate(self, model: RAPppModelProtocol, count: int) -> pd.DataFrame:
        """Sample ``count`` rows and unpack the vendor's object array."""
        return model.sample(count).apply(pd.to_numeric)
