"""Synthyverse generators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from privacypark.generators.actors._synthyverse_compat import fix_tabdiff
from privacypark.generators.actors.base import AbstractActor, reject_missing_values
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
# These models default to n_jobs=-1 within Synthyverse
JOBLIB_MODELS = frozenset({"smote", "synthpop", "xgbddpm", "xgbdiffusion"})


@register_provider(
    "synthyverse",
    pixi_env="env-synthyverse",
    cpu_pixi_env="env-synthyverse-cpu",
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
    num_gpus=lambda model: 1.0 if model in DEEP_MODELS else 0.05,
)
class SynthyverseActor(AbstractActor[Any]):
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

    def _column_types(self, data: pd.DataFrame, discrete_features: list[str] | None) -> tuple[list[str], list[str]]:
        """Use configured categorical columns, or infer types from encoder prefixes and pandas dtypes.

        Return continuous and categorical column names, in that order.
        """
        if discrete_features is None:
            return identify_column_types(data)
        categorical = [self._resolve_column(data, column) for column in discrete_features]
        return [column for column in data.columns if column not in categorical], categorical

    def build_model(self, data: pd.DataFrame, **model_params: Any) -> Any:
        """Build the selected generator."""
        if self._model_name == "smote" and not model_params.get("target_column"):
            raise ValueError("synthyverse:SMOTE requires an explicit model_params.target_column.")
        self._missing_imputation_method = model_params.get("missing_imputation_method", "drop")
        continuous, _ = self._column_types(data, self._fit_params.get("discrete_features"))
        reject_missing_values(data.loc[:, continuous], "synthyverse")
        varies = data.nunique(dropna=False) > 1  # noqa: PD101 - missing labels are distinct
        if self._model_name in UNCONDITIONAL_MODELS:
            model_params.setdefault("target_column", None)
        if target := model_params.get("target_column"):
            target = self._resolve_column(data, target)
            # When all columns constant, fit() repeats the row and the target is never used
            if not varies[target] and varies.any():
                raise ValueError(
                    f"synthyverse {self._model_name} requires a varying target_column; {target!r} is constant."
                )
            model_params["target_column"] = target
        elif self._model_name == "xgbddpm":
            # Upstream workaround (0.2.7): XGBDDPM reads a target even with model_per_label=False.
            # Choose a nonconstant column so preprocessing keeps it.
            model_params["target_column"] = next(iter(data.columns[varies]), None)
            model_params["model_per_label"] = False
        if self._model_name in JOBLIB_MODELS:
            # Use one job to match our CPU allocation and for reproducibility
            # (XGBDDPM's threads share a random number generator).
            model_params.setdefault("n_jobs", 1)
        self._set_seed(model_params, "random_state")
        model_cls = self._get_model_cls(self._model_name)
        model = model_cls(self._model_name, **model_params)
        if self._model_name == "tabdiff":
            fix_tabdiff(model.generator)
        return model

    def fit(
        self,
        model: Any,
        data: pd.DataFrame,
        *,
        discrete_features: list[str] | None = None,
    ) -> None:
        """Fit with the configured or inferred discrete columns."""
        self._constant_row = None
        if data.empty:
            raise ValueError("synthyverse requires a non-empty sample.")
        continuous, categorical = self._column_types(data, discrete_features)
        varies = data.nunique(dropna=False) > 1  # noqa: PD101 (missing labels are distinct)
        if not varies.any():
            self._constant_row = data.iloc[:1].copy()
            return

        if self._model_name == "tabddpm":
            # Upstream workaround (0.2.7): TabDDPM's _inverse_transform truncates integer columns.
            # Train them as floats so schema restoration rounds generated values.
            integer_columns = [column for column in continuous if pd.api.types.is_integer_dtype(data[column])]
            data = data.astype(dict.fromkeys(integer_columns, "float64"))
        model.fit(data, discrete_features=categorical)

    def generate(self, model: Any, count: int) -> pd.DataFrame:
        """Sample with the configured model seed (upstream defaults to zero) and restore column names."""
        generated = (
            self._constant_row.iloc[[0] * count].reset_index(drop=True)
            if self._constant_row is not None
            else model.sample(count, random_state=model.random_state)
        )
        return generated.rename(columns={new: old for old, new in self._renames.items()})
