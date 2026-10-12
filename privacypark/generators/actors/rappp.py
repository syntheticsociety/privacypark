"""RAP++ models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import (
    DEFAULT_DELTA,
    AbstractActor,
    BoundsMixin,
    reject_missing_values,
    validate_privacy_budget,
)
from privacypark.generators.columns import identify_column_types
from privacypark.generators.registry import register_provider


def _encoded_column(name: str, columns: list[str]) -> str:
    """Return the encoded column of an original column name."""
    matches = [column for column in columns if name in (column, column.split("__", 1)[-1])]
    if len(matches) != 1:
        raise ValueError(f"rappp's target {name!r} must name one categorical column, among {columns}.")
    return matches[0]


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
    needs_bounds=True,
)
class RAPppActor(BoundsMixin, AbstractActor[RAPppModelProtocol]):
    """Run RAP++."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.rappp import RAPppModel

        return {"rappp": RAPppModel}

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        reject_missing_values(data, "RAP++")
        return data

    def _categories(self, column: str) -> list[Any]:
        """Return a column's population categories; a numeric range stands for the integer codes in it."""
        if not self._bounds:
            raise ValueError("rappp needs the population bounds of the encoded columns.")
        bound = self._bounds[column]
        return list(bound.get("categories") or range(round(bound["min"]), round(bound["max"]) + 1))

    def build_model(self, data: pd.DataFrame, *, target: str | None = None, **model_params: Any) -> RAPppModelProtocol:
        self._get_model_cls(self._model_name)
        continuous, categorical = identify_column_types(data)
        model_params.setdefault("categorical_columns", [str(column) for column in categorical])
        model_params.setdefault("continuous_columns", [str(column) for column in continuous])
        if target is not None:
            target = _encoded_column(target, categorical)
            model_params["target_columns"] = [target]
            self.run_metadata["target"] = target.split("__", 1)[-1]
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
        _, categorical = identify_column_types(data)
        # Include population categories absent from the sample.
        categories = {column: self._categories(column) for column in categorical}
        model.fit(data, epsilon=epsilon, delta=delta, categories=categories)
        self.run_metadata.update(model.run_info)
        self.run_metadata["epsilon"] = epsilon

    def generate(self, model: RAPppModelProtocol, count: int) -> pd.DataFrame:
        """Sample ``count`` rows and unpack the vendor's object array."""
        return model.sample(count).apply(pd.to_numeric)
