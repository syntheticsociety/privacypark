"""Conventions for prepared columns and kinds of values they contain."""

from __future__ import annotations

import logging

from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


def ensure_numpy_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with no pandas extension dtype, only numpy ones.

    Text, category, and nullable-boolean columns become ``object``. Nullable numeric columns
    (``Int64``, ``Float64``, ...) become the corresponding numpy dtype, and ``float64`` when any
    value is missing. Missing values become ``numpy.nan``, not ``pandas.NA``, which numpy functions
    cannot handle.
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
        elif isinstance(series.dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_numeric_dtype(series.dtype):
            # An Int64 column with missing values cannot be easily converted to a numpy integer:
            # pandas falls back to float64, which keeps the missing values as nan.
            df[col] = series.to_numpy(dtype=float, na_value=np.nan) if series.isna().any() else series.to_numpy()
    return df


def fits_integer_dtype(values: pd.Series, dtype: np.dtype) -> bool:
    """Return whether every value in a pandas Series can be safely cast to a given integer type."""
    numeric = values.to_numpy(dtype=float)
    info = np.iinfo(dtype)
    # float(info.max) rounds up to 2**63 for int64, so "<= info.max" would let that
    # overflow go through. We use "< max + 1" to keep the comparison exact in float64.
    in_range = (numeric >= float(info.min)) & (numeric < float(info.max) + 1.0)
    return bool(np.all(in_range & (numeric == np.round(numeric))))


def restore_dtypes(data: pd.DataFrame, dtypes: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Cast each column back to a recorded data type.

    Integer and boolean columns are rounded first: generators return floats, and casting a value
    like 0.3 straight to bool would turn it into True instead of the nearest original value,
    False. A column that cannot be cast (for example an integer column that now contains NaN, or
    a value too large for its type) keeps its current type.

    Returns the DataFrame and the names of the columns that could not be cast.
    """
    failed_columns: list[str] = []
    for column, dtype in dtypes.items():
        try:
            values = data[column]
            if isinstance(values.dtype, pd.CategoricalDtype):
                values = values.astype(values.cat.categories.dtype)
            if isinstance(dtype, pd.CategoricalDtype):
                invalid = values.notna() & ~values.isin(dtype.categories)
                if invalid.any():
                    raise ValueError  # noqa: TRY301
            needs_rounding = pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
            if needs_rounding:
                values = pd.to_numeric(values, errors="raise").round()
            if pd.api.types.is_integer_dtype(dtype) and not fits_integer_dtype(values, np.dtype(dtype)):
                # numpy casts an overflow to int instead of raising an error
                raise OverflowError  # noqa: TRY301
            data[column] = values.astype(dtype)
        except (OverflowError, TypeError, ValueError):  # noqa: PERF203
            log.warning("Could not restore the original data type for column %s", column)
            failed_columns.append(str(column))
    return data, failed_columns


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


def identify_discrete_columns(df: pd.DataFrame, *, nunique_threshold: int = 50) -> list[str]:
    """Return columns that common tabular models should treat as discrete."""
    return [
        column
        for column in df.columns
        if (
            isinstance(df[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(df[column].dtype)
            or pd.api.types.is_bool_dtype(df[column])
            or (pd.api.types.is_integer_dtype(df[column]) and df[column].nunique() < nunique_threshold)
        )
    ]
