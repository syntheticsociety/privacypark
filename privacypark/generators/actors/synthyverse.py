"""Synthyverse generators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.columns import identify_discrete_columns
from privacypark.generators.registry import register_provider


GENERATOR_NAMES = frozenset(
    {
        "arf",
        "cdtd",
        "ctgan",
        "smote",
        "synthpop",
        "tabcascade",
        "tabddpm",
        "tabdiff",
        "tabsyn",
        "tvae",
        "univariate",
        "xgbddpm",
        "xgbdiffusion",
    }
)

DEEP_MODELS = frozenset({"cdtd", "ctgan", "tabcascade", "tabddpm", "tabdiff", "tabsyn", "tvae"})
UNCONDITIONAL_MODELS = frozenset({"tabddpm", "tabsyn"})


@register_provider(
    "synthyverse",
    pixi_env="env-synthyverse",
    cpu_pixi_env="env-synthyverse-cpu",
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
    num_gpus=lambda model: 1.0 if model in DEEP_MODELS else 0.05,
)
class SynthyverseActor(AbstractActor[ModelProtocol]):
    """Run a Synthyverse generator."""

    _renames: dict[Any, str]

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        """Map each name to the shared wrapper."""
        from synthyverse.generators import SynthyverseGenerator

        return dict.fromkeys(GENERATOR_NAMES, SynthyverseGenerator)

    @staticmethod
    def _safe_names(columns: list[Any]) -> dict[Any, str]:
        """Replace whitespace without creating duplicate names."""
        renames: dict[Any, str] = {}
        used = set(columns)
        for column in columns:
            safe = "_".join(str(column).split())
            while safe != column and safe in used:
                safe += "_"
            if safe != column:
                renames[column] = safe
                used.add(safe)
        return renames

    def _resolve_column(self, data: pd.DataFrame, name: str) -> str:
        """Find a configured column after encoding and renaming."""
        sources = self._columns or list(data.columns)
        renamed = {column: self._renames.get(column, str(column)) for column in sources}
        # Prefer an exact source-name match before suffix matching.
        exact = [renamed[col] for col in sources if str(col) == name]
        if len(exact) == 1 and exact[0] in data.columns:
            return exact[0]
        # Existing encoded column (e.g. passthrough__target_name) takes priority.
        if name in data.columns:
            return name
        suffix = [renamed[col] for col in sources if str(col).endswith(f"__{name}")]
        matches = list(dict.fromkeys(suffix))
        if len(matches) == 1 and matches[0] in data.columns:
            return matches[0]
        raise ValueError(f"Column {name!r} does not resolve uniquely in {list(data.columns)}.")

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        self._columns = self._columns or list(data.columns)
        self._renames = self._safe_names(self._columns)
        return data.rename(columns=self._renames)

    def build_model(self, data: pd.DataFrame, **model_params: Any) -> ModelProtocol:
        """Build the selected generator."""
        if self._model_name in UNCONDITIONAL_MODELS:
            model_params.setdefault("target_column", None)
        if target := model_params.get("target_column"):
            model_params["target_column"] = self._resolve_column(data, target)
        self._set_seed(model_params, "random_state")
        model_cls = self._get_model_cls(self._model_name)
        return model_cls(self._model_name, **model_params)

    def fit(
        self,
        model: ModelProtocol,
        data: pd.DataFrame,
        *,
        discrete_features: list[str] | None = None,
    ) -> None:
        """Fit with the configured or inferred discrete columns."""
        discrete = (
            identify_discrete_columns(data)
            if discrete_features is None
            else [self._resolve_column(data, column) for column in discrete_features]
        )
        model.fit(data, discrete_features=discrete)

    def generate(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        """Generate rows and restore renamed columns."""
        return model.sample(count).rename(columns={safe: original for original, safe in self._renames.items()})
