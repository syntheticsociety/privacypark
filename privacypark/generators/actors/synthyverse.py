"""Synthyverse generators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.columns import identify_column_types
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
    _constant_row: pd.DataFrame | None = None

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
            target = self._resolve_column(data, target)
            varies = data.nunique(dropna=False) > 1  # noqa: PD101 (synthyverse counts missing values too)
            # When all columns constant, fit() repeats the row and the target is never used
            if not varies[target] and varies.any():
                raise ValueError(
                    f"synthyverse {self._model_name} requires a varying target_column; {target!r} is constant."
                )
            model_params["target_column"] = target
        elif self._model_name == "xgbddpm":
            # XGBDDPM still reads a target column when it learns all columns together.
            # Give it a column that will survive removal of constant columns.
            varying_columns = data.columns[data.nunique(dropna=False) > 1]  # noqa: PD101 - use the same check as synthyverse
            model_params["target_column"] = next(iter(varying_columns), None)
            model_params["model_per_label"] = False
        if self._model_name == "synthpop" and len(data) < 25 and "honest_trees" not in model_params:
            model_params["honest_trees"] = False
            self._log_info("Setting synthpop honest_trees=False: the sample has %d rows, fewer than 25.", len(data))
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
        self._constant_row = None
        if data.empty:
            raise ValueError("synthyverse requires a non-empty sample.")
        varying_columns = set(data.columns[data.nunique(dropna=False) > 1])  # noqa: PD101 - use the same check as synthyverse
        if not varying_columns:
            self._constant_row = data.iloc[:1].copy()
            return

        continuous, discrete = identify_column_types(data)
        if discrete_features is not None:
            discrete = [self._resolve_column(data, column) for column in discrete_features]
            continuous = [column for column in data.columns if column not in discrete]
        label = "synthyverse:tabsyn" if self._model_name == "tabsyn" else f"synthyverse {self._model_name}"
        categorical_columns = varying_columns.intersection(discrete)
        if self._model_name in {"cdtd", "tabdiff", "tabsyn", "smote"} and not categorical_columns:
            raise ValueError(f"{label} requires at least one varying categorical column.")
        if self._model_name in {"cdtd", "tabcascade", "tabsyn"} and not varying_columns.intersection(continuous):
            raise ValueError(f"{label} requires at least one varying continuous column.")
        if self._model_name == "tabsyn":
            _check_tabsyn_validation(model.generator, data, discrete)
        model.fit(data, discrete_features=discrete)

    def generate(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        """Generate rows and restore renamed columns."""
        generated = (
            self._constant_row.iloc[[0] * count].reset_index(drop=True)
            if self._constant_row is not None
            else model.sample(count)
        )
        return generated.rename(columns={new: old for old, new in self._renames.items()})
