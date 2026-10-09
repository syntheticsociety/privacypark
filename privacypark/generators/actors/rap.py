"""RAP models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import DEFAULT_DELTA, AbstractActor, DomainMixin, validate_privacy_budget
from privacypark.generators.devices import torch_device
from privacypark.generators.registry import register_provider


class RAPModelProtocol(Protocol):
    seed: int
    run_info: dict[str, Any]  # how the last fit ran (saved in the run's profile)

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def generate(self, count: int, **kwargs: Any) -> pd.DataFrame: ...


@register_provider(
    "rap",
    pixi_env="env-rap",
    cpu_pixi_env="env-rap-cpu",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="kbin",
    num_gpus=1.0,
    needs_domain=True,
)
class RAPActor(DomainMixin, AbstractActor[RAPModelProtocol]):
    """Run RAP models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.rap import RAPModel, RAPSoftmaxModel

        return {"rap": RAPModel, "rapsoftmax": RAPSoftmaxModel}

    def seed_model(self, model: RAPModelProtocol, seed: int) -> None:
        model.seed = seed

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reject negative values, which RAP cannot encode."""
        offending = {}
        for column in data.columns:
            values = data[column]
            if not pd.api.types.is_numeric_dtype(values):
                continue
            rejected = sorted(float(value) for value in values[values < 0].dropna().unique())
            # missing values are listed by hand: pd.NA has no float form, and nan refuses to sort
            if values.isna().any():
                rejected.append(float("nan"))
            if rejected:
                offending[column] = rejected
        if offending:
            listed = "; ".join(f"{column!r} contains {values}" for column, values in offending.items())
            raise ValueError(
                f"RAP cannot encode these values: {listed}. privacypark encodes missing and undeclared values "
                "as -1. Impute or drop missing values and declare every category before fitting."
            )
        return data

    def fit(
        self,
        model: RAPModelProtocol,
        data: pd.DataFrame,
        *,
        epsilon: float | None = None,
        delta: float | None = None,
        T: int | None = None,
        domain: str | Mapping[str, int] | None = None,
        device: str | None = None,
    ) -> None:
        if epsilon is not None:
            delta = DEFAULT_DELTA if delta is None else delta
            validate_privacy_budget(epsilon, delta)
        # model.fit() defaults to "cuda", which is not available on a CPU-only machine
        params = {
            "epsilon": epsilon,
            "delta": delta,
            "T": T,
            "domain": domain if domain is not None else self._domain,
            "device": device or torch_device(),
        }
        model.fit(data, **{name: value for name, value in params.items() if value is not None})
        self.run_metadata.update(getattr(model, "run_info", {}))

    def generate(self, model: RAPModelProtocol, count: int, **gen_params: Any) -> pd.DataFrame:
        return model.generate(count, **gen_params)
