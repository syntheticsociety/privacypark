"""Conventions for prepared columns and kinds of values they contain."""

from __future__ import annotations

import logging

from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


def ensure_numpy_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy whose text, category, and nullable-boolean columns use numpy's ``object`` type.

    Missing values become ``numpy.nan``, not ``pandas.NA``, which numpy functions cannot handle.
    """
    df = df.copy()
    for col in df.columns:
        series = df[col]
        if (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or isinstance(series.dtype, pd.BooleanDtype)
        ):
            converted = series.astype(object)
            df[col] = converted.where(converted.notna(), np.nan) if converted.isna().any() else converted
    return df


def ensure_parquet_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy whose columns can survive a round trip through parquet.

    fastparquet silently writes an ``object`` column of booleans with gaps as ``float64``,
    turning True/False into 1.0/0.0; pandas' nullable boolean type round-trips intact.
    """
    df = df.copy()
    for col in df.columns:
        series = df[col]
        if series.dtype != object:
            continue
        observed = series.dropna()
        if len(observed) and all(isinstance(value, bool) for value in observed):
            df[col] = series.astype("boolean")
    return df


class Prefixes(str, Enum):
    """Prefix that ColumnTransformer gives to each encoded column.

    Inherit from ``str`` instead of using ``StrEnum``, which was added in Python
    3.11 (some generator environments import this module and only support Python 3.10).

    We use both ``PASSTHROUGH`` and ``PASSTHROUGH_EXTRA``  so number and category columns
    can use separate steps in the same ``ColumnTransformer``.
    """

    MINMAX = "minmax"
    KBIN = "kbin"
    ONEHOT = "nominal_onehot"
    ORDINAL = "ordinal"
    NOMINAL_AS_ORDINAL = "nominal_as_ordinal"
    PASSTHROUGH = "passthrough"
    PASSTHROUGH_EXTRA = "passthrough_extra"

    def __str__(self) -> str:
        return str(self.value)


ColumnKind = Literal["continuous", "categorical"]

# The ``passthrough`` step receives nominal features and ``passthrough_extra`` continuous ones
PREFIX_KINDS: dict[Prefixes, ColumnKind] = {
    Prefixes.MINMAX: "continuous",
    Prefixes.KBIN: "continuous",
    Prefixes.ONEHOT: "categorical",
    Prefixes.ORDINAL: "categorical",
    Prefixes.NOMINAL_AS_ORDINAL: "categorical",
    Prefixes.PASSTHROUGH: "categorical",
    Prefixes.PASSTHROUGH_EXTRA: "continuous",
}


# Longest first: "passthrough_extra__x" also starts with "passthrough"
_PREFIXES_LONGEST_FIRST = sorted(PREFIX_KINDS.items(), key=lambda item: -len(item[0].value))


def prefix_kind(column: str) -> ColumnKind | None:
    """Return the kind of feature an encoded column holds, or None if it has no known prefix."""
    return next((kind for prefix, kind in _PREFIXES_LONGEST_FIRST if column.startswith(prefix.value)), None)


def identify_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into (continuous, categorical) by encoder prefix, then by dtype.

    First use the prefix added while preparing the data. For an unchanged or
    unfamiliar column, use its pandas data type instead.
    """
    continuous_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        kind = prefix_kind(col)
        if kind == "continuous":
            continuous_cols.append(col)
            continue
        if kind == "categorical":
            categorical_cols.append(col)
            continue

        if kind is None:
            log.warning("Column %s has no known encoder prefix; classifying it by dtype.", col)

        if pd.api.types.is_float_dtype(df[col]):
            continuous_cols.append(col)
        elif pd.api.types.is_bool_dtype(df[col]) or df[col].dtype.kind in "iOSU":
            categorical_cols.append(col)

    return continuous_cols, categorical_cols


def identify_continuous(df: pd.DataFrame) -> list[str]:
    """Return columns that were likely encoded as continuous features."""
    return identify_column_types(df)[0]


def identify_categorical(df: pd.DataFrame) -> list[str]:
    """Return columns that were likely encoded as categorical features (nominal or ordinal)."""
    return identify_column_types(df)[1]
