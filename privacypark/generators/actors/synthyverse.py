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


def _check_tabsyn_validation(tabsyn: Any, data: pd.DataFrame, discrete: list[str]) -> None:
    """Fail when TabSyn would select its VAE on an empty validation split.

    TabSyn drops the validation rows that hold a category its training rows lack (tabsyn_generator/tabsyn.py,
    _fit). With none left its validation loss is NaN, and it keeps the VAE's initial weights.
    """
    from sklearn.model_selection import train_test_split

    target = tabsyn.target_column
    train, valid = train_test_split(
        data[discrete],
        test_size=tabsyn.val_size,
        random_state=tabsyn.random_state,
        stratify=data[target] if target in discrete else None,
    )
    if not valid.apply(lambda column: column.isin(train[column.name])).all(axis=1).any():
        raise ValueError(
            "synthyverse:tabsyn cannot validate its VAE: its validation split contains only category data "
            "missing from its training data. Try merging rare categories or using a larger sample."
        )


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
        if self._model_name == "tabsyn":
            varying_columns = set(data.columns[data.nunique(dropna=False) > 1])  # noqa: PD101
            continuous = [column for column in data.columns if column not in discrete]
            if not varying_columns.intersection(discrete):
                raise ValueError("synthyverse:tabsyn requires at least one varying categorical column.")
            if not varying_columns.intersection(continuous):
                raise ValueError("synthyverse:tabsyn requires at least one varying continuous column.")
            _check_tabsyn_validation(model.generator, data, discrete)
        model.fit(data, discrete_features=discrete)

    def generate(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        """Generate rows and restore renamed columns."""
        return model.sample(count).rename(columns={safe: original for original, safe in self._renames.items()})
