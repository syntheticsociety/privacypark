"""CTAB-GAN+."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, reject_missing_values
from privacypark.generators.columns import prefix_kind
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
        problem_type: Mapping[str, str] | None = None,
    ) -> None:
        """Fit CTAB-GAN+ with column types and an optional task target (pre-encoding names)."""
        problem_type = problem_type or {}
        if problem_type and (len(problem_type) != 1 or not set(problem_type) <= {"Classification", "Regression"}):
            raise ValueError(
                "CTAB-GAN+ problem_type must follow the form {'Classification': column} or {'Regression': column}."
            )
        names = {column.split("__", 1)[-1]: column for column in data.columns}
        if missing := sorted(set(problem_type.values()) - names.keys()):
            self._log_warning("Ignoring CTAB-GAN+ targets %s: not in the training data.", missing)
        problem = {key: names[target] for key, target in problem_type.items() if target in names}
        categorical = [
            index
            for index, column in enumerate(data.columns)
            if prefix_kind(column) == "categorical" or data[column].eq(data[column].iloc[0]).all()
        ]
        model.fit(data, categorical=categorical, type=problem)

    def generate(self, model: CTABGANModelProtocol, count: int) -> pd.DataFrame:
        return pd.DataFrame(model.sample(count), columns=self._columns)
