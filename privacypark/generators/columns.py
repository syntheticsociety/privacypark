"""Conventions for prepared columns and kinds of values they contain."""

from __future__ import annotations

import logging

from enum import Enum
from typing import Literal

import pandas as pd


log = logging.getLogger(__name__)


def ensure_numpy_dtypes(df: pd.DataFrame, *, encode_categorical: bool = False) -> pd.DataFrame:
    """Return a copy whose columns use data types supported by NumPy libraries.

    pandas has special types such as ``Int64``, ``Float64``, and ``string`` that
    can hold missing values. Some libraries do not support these types.

    Text and category columns normally become ``object`` columns, which keeps
    their labels unchanged. When ``encode_categorical`` is true, they become
    integer labels for generators that accept only numbers. Integer and Boolean
    columns with missing values use a broader type because their NumPy types
    cannot hold missing values.
    """
    df = df.copy()
    for col in df.columns:
        series = df[col]
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(dtype):
            df[col] = pd.Categorical(series).codes if encode_categorical else series.astype(object)
        elif pd.api.types.is_extension_array_dtype(dtype):
            numpy_dtype = getattr(dtype, "numpy_dtype", None)
            if numpy_dtype is None:
                # Types such as intervals, periods, time-zone-aware dates, and
                # sparse values have no direct NumPy equivalent.
                msg = (
                    f"Column {col!r} has the pandas extension dtype {dtype}, which has no numpy "
                    "equivalent. Convert it to a numeric or string column before generation."
                )
                raise ValueError(msg)
            if numpy_dtype.kind in "iub" and series.isna().any():
                # A standard integer cannot hold a missing value. A broader type
                # preserves the data instead of failing during conversion.
                df[col] = series.astype("float64" if numpy_dtype.kind in "iu" else object)
            else:
                df[col] = series.astype(numpy_dtype)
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


ColumnKind = Literal["continuous", "categorical", "passthrough"]

PREFIX_KINDS: dict[Prefixes, ColumnKind] = {
    Prefixes.MINMAX: "continuous",
    Prefixes.KBIN: "continuous",
    Prefixes.ONEHOT: "categorical",
    Prefixes.ORDINAL: "categorical",
    Prefixes.NOMINAL_AS_ORDINAL: "categorical",
    Prefixes.PASSTHROUGH: "passthrough",
    Prefixes.PASSTHROUGH_EXTRA: "passthrough",
}

CONTINUOUS_PREFIXES = tuple(prefix.value for prefix, kind in PREFIX_KINDS.items() if kind == "continuous")
CATEGORICAL_PREFIXES = tuple(prefix.value for prefix, kind in PREFIX_KINDS.items() if kind == "categorical")
PASSTHROUGH_PREFIXES = tuple(prefix.value for prefix, kind in PREFIX_KINDS.items() if kind == "passthrough")


def identify_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into (continuous, categorical) by encoder prefix, then by dtype.

    First use the prefix added while preparing the data. For an unchanged or
    unfamiliar column, use its pandas data type instead.
    """
    continuous_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        kind = next((kind for prefix, kind in PREFIX_KINDS.items() if col.startswith(prefix.value)), None)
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
