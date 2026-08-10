"""dpmm marginal models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, validate_privacy_budget
from privacypark.generators.columns import identify_column_types
from privacypark.generators.registry import register_provider


PROCESSING_FRACTION = 0.1


class DPMMModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def generate(self, **kwargs: Any) -> pd.DataFrame: ...


def build_domain(
    bounds: Mapping[str, Mapping[str, Any]], data: pd.DataFrame
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Translate continuous ranges and category codes into a dpmm domain."""
    continuous, _ = identify_column_types(data)
    continuous = set(continuous)
    domain: dict[str, dict[str, Any]] = {}
    categorical: list[str] = []

    for column in data.columns:
        entry = bounds.get(column)
        if entry is None:
            continue
        if column in continuous and "categories" not in entry:
            domain[column] = {"lower": entry["min"], "upper": entry["max"]}
            continue

        categories = entry.get("categories")
        if categories is None:
            categories = range(round(entry["min"]), round(entry["max"]) + 1)
        domain[column] = {"categories": list(categories)}
        categorical.append(column)

    return domain, categorical


@register_provider(
    "dpmm",
    pixi_env="env-dpmm",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_cpus=2.0,
    needs_bounds=True,
)
class DPMMActor(AbstractActor[DPMMModelProtocol]):
    """Run dpmm AIM, MST, and PrivBayes with fixed PrivTree preprocessing."""

    _bounds: dict[str, dict[str, Any]] | None = None
    _domain: dict[str, dict[str, Any]] | None = None

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from dpmm.pipelines import AIMPipeline, MSTPipeline, PrivBayesPipeline

        return {"aim": AIMPipeline, "mst": MSTPipeline, "privbayes": PrivBayesPipeline}

    def set_bounds(self, bounds: dict[str, dict[str, Any]]) -> None:
        self._bounds = bounds

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Build the domain and mark category codes as categorical."""
        if not self._bounds:
            raise ValueError(f"dpmm:{self._model_name} needs bounds for every prepared column.")

        domain, categorical = build_domain(self._bounds, data)
        missing = [column for column in data.columns if column not in domain]
        if missing:
            raise ValueError(f"No bounds provided for dpmm column(s) {missing}.")

        data = data.copy()
        for column in categorical:
            missing_before = data[column].isna().sum()
            data[column] = pd.Categorical(data[column], categories=domain[column]["categories"])
            if data[column].isna().sum() > missing_before:
                raise ValueError(f"Column {column!r} contains a code outside its bounds.")

        self._domain = domain
        return data

    def build_model(
        self,
        data: pd.DataFrame,  # noqa: ARG002
        *,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        n_jobs: int = 2,
    ) -> DPMMModelProtocol:
        """Build dpmm with a fixed 90/10 model and preprocessing budget split."""
        validate_privacy_budget(epsilon, delta)
        proc_epsilon = epsilon * PROCESSING_FRACTION
        model_cls = self._get_model_cls(self._model_name)
        self._log_info(
            "Fitting dpmm:%s with model epsilon=%g and processing epsilon=%g at delta=%g",
            self._model_name,
            epsilon - proc_epsilon,
            proc_epsilon,
            delta,
        )
        return model_cls(
            epsilon=epsilon - proc_epsilon,
            proc_epsilon=proc_epsilon,
            delta=delta,
            n_jobs=n_jobs,
        )

    def fit(self, model: DPMMModelProtocol, data: pd.DataFrame) -> None:
        """Fit with the declared domain and run seed."""
        params: dict[str, Any] = {}
        self._set_seed(params, "random_state")
        domain = {column: dict(entry) for column, entry in (self._domain or {}).items()}
        model.fit(data, domain=domain, **params)

    def generate(self, model: DPMMModelProtocol, count: int) -> pd.DataFrame:
        """Sample exactly the requested rows."""
        params: dict[str, Any] = {}
        self._set_seed(params, "random_state")
        data = model.generate(n_records=count, **params)
        if len(data) != count:
            raise RuntimeError(f"dpmm:{self._model_name} returned {len(data)} of {count} requested rows.")
        return data
