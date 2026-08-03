from __future__ import annotations

import logging
import sys

from typing import Literal


if sys.version_info >= (3, 11):
    from enum import StrEnum
else:  # Python 3.10
    from enum import Enum

    class StrEnum(str, Enum):
        """Small Python 3.10-compatible fallback for enum.StrEnum."""

        def __str__(self) -> str:
            return str(self.value)


import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OneHotEncoder, OrdinalEncoder

from privacypark.datatypes import ContinuousEncoderType, DomainConfig, FeatureType, NominalEncoderType


log = logging.getLogger(__name__)

DPartBound = dict[str, float | list]


class _ReversibleKBinsDiscretizer(KBinsDiscretizer):
    """Preserve constant source values that scikit-learn otherwise decodes as NaN."""

    def fit(self, X, y=None, **fit_params):
        values = np.asarray(X)
        fitted = super().fit(X, y, **fit_params)
        self.constant_values_ = {
            index: values[0, index] for index, bin_count in enumerate(self.n_bins_) if bin_count == 1
        }
        return fitted

    def inverse_transform(self, Xt):
        with np.errstate(invalid="ignore"):
            values = super().inverse_transform(Xt)
        for index, constant in self.constant_values_.items():
            values[:, index] = constant
        return values


def ensure_numpy_dtypes(df: pd.DataFrame, *, encode_categorical: bool = False) -> pd.DataFrame:
    """Convert pandas extension dtypes to numpy-compatible types.

    pandas 2.x uses nullable Arrow dtypes (Float64Dtype, Int64Dtype, etc.)
    by default when reading parquet files. Some libraries use numpy's
    np.issubdtype() which cannot handle these ExtensionDtype objects.

    String and category columns are preserved as object dtype by default so
    passthrough encoders keep their labels. Set encode_categorical=True for
    providers that require numeric categorical codes.

    Args:
        df: DataFrame potentially with extension or object dtypes
        encode_categorical: Convert string/category/object columns to categorical integer codes

    Returns:
        DataFrame with numpy-compatible dtypes
    """
    df = df.copy()
    for col in df.columns:
        series = df[col]
        dtype = series.dtype
        is_categorical = isinstance(dtype, pd.CategoricalDtype)
        is_string = pd.api.types.is_string_dtype(dtype)
        if is_categorical or is_string:
            if encode_categorical:
                df[col] = pd.Categorical(series).codes
            else:
                df[col] = series.astype(object)
        elif pd.api.types.is_extension_array_dtype(dtype):
            # Convert pandas extension dtypes (Float64Dtype, Int64Dtype, etc.) to numpy dtypes
            df[col] = series.astype(dtype.numpy_dtype)
    return df


class Prefixes(StrEnum):
    MINMAX = "minmax"
    KBIN = "kbin"
    ONEHOT = "nominal_onehot"
    ORDINAL = "ordinal"
    NOMINAL_AS_ORDINAL = "nominal_as_ordinal"
    PASSTHROUGH = "passthrough"
    PASSTHROUGH_EXTRA = "passthrough_extra"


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


def make_preprocessor_from_domain_config(
    domain_conf: DomainConfig, nominal_encoder: NominalEncoderType, continuous_encoder: ContinuousEncoderType
) -> ColumnTransformer:
    """Creates a column transformer preprocessor based on the provided domain configuration.

    Args:
        domain_conf (DomainConfig): The domain configuration object that specifies the features and their types.
        nominal_encoder: Specifies how to encode nominal features. Must be one of
                         'passthrough', 'OneHotEncoder', or 'OrdinalEncoder'.
        continuous_encoder: Specifies how to encode continuous features. Must be one of
                            'minmax' or 'kbin', where 'kbin' uses KBinsDiscretizer to discretize the data.

    Returns:
        ColumnTransformer: Preprocessor that applies:
            - MinMaxScaler or KBinsDiscretizer to continuous columns
            - OrdinalEncoder to ordinal columns (manual and auto)
            - OneHotEncoder OrdinalEncoder or PassThrough to nominal columns
    """
    transformers = []

    def add_ordinal_transformers(name: str, columns: list[str], categories: dict[str, list[str]] | None = None) -> None:
        categories = categories or {}
        manual = [col for col in columns if categories.get(col)]
        for suffix, cols, values in (
            ("manual", manual, [categories[col] for col in manual]),
            ("auto", [col for col in columns if col not in manual], "auto"),
        ):
            if cols:
                # We encode unknown categories to -1 and missing values to -2. Both decode
                # back to NaN in inverse_transform_columns
                encoder = OrdinalEncoder(
                    categories=values,
                    dtype=int,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                )
                transformers.append((f"{name}_{suffix}", encoder, cols))

    continuous_cols, ordinal_cols, nominal_cols = [], [], []
    for col, feat in domain_conf.features.items():
        if feat == FeatureType.continuous:
            continuous_cols.append(col)
        elif feat == FeatureType.ordinal:
            ordinal_cols.append(col)
        elif feat == FeatureType.nominal:
            nominal_cols.append(col)

    if continuous_cols:
        if continuous_encoder == "minmax":
            transformers.append((Prefixes.MINMAX.value, MinMaxScaler(), continuous_cols))
        elif continuous_encoder == "kbin":
            transformers.append(
                (
                    Prefixes.KBIN.value,
                    _ReversibleKBinsDiscretizer(
                        n_bins=domain_conf.preprocessing.continuous_binning,
                        encode="ordinal",
                        strategy="uniform",
                        # No subsampling: sklearn defaults to drawing 200k rows from the *global*
                        # numpy RNG, making bin edges nondeterministic on large datasets
                        subsample=None,
                    ),
                    continuous_cols,
                )
            )
        elif continuous_encoder == "passthrough":
            transformers.append((Prefixes.PASSTHROUGH_EXTRA.value, "passthrough", continuous_cols))

    add_ordinal_transformers(Prefixes.ORDINAL.value, ordinal_cols, domain_conf.features_categories)

    if nominal_cols:
        if nominal_encoder == "OneHotEncoder":
            transformers.append(
                (
                    Prefixes.ONEHOT.value,
                    OneHotEncoder(dtype=int, drop="first", handle_unknown="ignore", sparse_output=False),
                    nominal_cols,
                )
            )
        elif nominal_encoder == "OrdinalEncoder":
            add_ordinal_transformers(Prefixes.NOMINAL_AS_ORDINAL.value, nominal_cols)
        elif nominal_encoder == "passthrough":
            transformers.append((Prefixes.PASSTHROUGH.value, "passthrough", nominal_cols))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    preprocessor.set_output(transform="pandas")
    return preprocessor


def transform_data(
    df: pd.DataFrame,
    domain_conf: DomainConfig,
    nominal_encoder: NominalEncoderType,
    continuous_encoder: ContinuousEncoderType,
) -> tuple[pd.DataFrame, ColumnTransformer]:
    if df.shape[0] == 0:
        msg = "The provided DataFrame is empty and cannot be transformed by ColumnTransformer."
        raise ValueError(msg)

    # Validate the dataset against the domain configuration
    domain_conf.validate_dataset(df)

    processor = make_preprocessor_from_domain_config(domain_conf, nominal_encoder, continuous_encoder)

    # Handle OneHotEncoder edge case: adjust drop strategy for single-category columns
    if nominal_encoder == "OneHotEncoder":
        nominal_cols = [col for col, feat in domain_conf.features.items() if feat == "nominal"]
        for _, transformer, cols in processor.transformers:
            if isinstance(transformer, OneHotEncoder) and cols == nominal_cols:
                if any(len(df[col].unique()) <= 1 for col in nominal_cols):
                    transformer.drop = None
                break

    preprocessed_df: pd.DataFrame = processor.fit_transform(df)  # type: ignore[assignment]
    return preprocessed_df, processor


def inverse_transform_data(data: pd.DataFrame, processor: ColumnTransformer) -> pd.DataFrame:
    """
    Inverse transformations applied by a scikit-learn ColumnTransformer to recover the original data.

    This function iterates over the transformation steps in reverse order to
    ensure that the inversion accurately reconstructs the original dataset.

    Parameters:
        data (pandas.DataFrame): The transformed DataFrame. It must be a pandas DataFrame.
        processor (ColumnTransformer): A fitted scikit-learn ColumnTransformer that was used to transform the data.

    Returns:
        pandas.DataFrame: A DataFrame with the transformations inverted, maintaining the column order
                          as specified by processor.feature_names_in_.
    """
    expected_columns = list(processor.get_feature_names_out())
    if list(data.columns) != expected_columns:
        msg = (
            "Encoded data columns do not match the fitted encoder output; positional inverse "
            f"transform would mis-decode. Expected {expected_columns}, got {list(data.columns)}."
        )
        raise ValueError(msg)

    inv_data = data.copy()

    log.debug("Transforming dataframe from %s to %s", processor.feature_names_in_, processor.get_feature_names_out())
    log.debug("Using %s (len: %d) transformers", processor.transformers_, len(processor.transformers_))

    output_indices = processor.output_indices_
    for t_name, t, t_cols in processor.transformers_[::-1]:
        if len(t_cols) == 0 or t == "drop":
            continue

        slice_ = output_indices[t_name]
        t_indices = list(range(slice_.start, slice_.stop, 1 if slice_.step is None else slice_.step))
        slice_data = data.iloc[:, t_indices].to_numpy().copy()

        inv_cols = inverse_transform_columns(data, t, t_cols, t_indices, slice_data)

        if set(inv_cols.columns).issubset(inv_data.columns):
            inv_data[inv_cols.columns] = inv_cols
        else:
            inv_data = pd.concat([inv_data, inv_cols], axis=1)

    return inv_data[processor.feature_names_in_]


def inverse_transform_columns(
    data: pd.DataFrame, t: str | BaseEstimator, t_cols: list, t_indices: list, slice_data: np.ndarray
) -> pd.DataFrame:
    inv_cols = None
    if t == "passthrough":
        inv_cols = pd.DataFrame(data.iloc[:, t_indices].values, columns=t_cols, index=data.index)
    elif isinstance(t, KBinsDiscretizer):
        slice_data = np.clip(np.round(slice_data), 0, t.n_bins_ - 1).astype(int)
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)
    elif isinstance(t, MinMaxScaler):
        slice_data = np.clip(slice_data, *t.feature_range)
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)
    elif isinstance(t, OrdinalEncoder):
        slice_data = np.round(slice_data).astype(int)
        # Negative codes act as sentinels (unknown -> -1, missing -> -2). An unknown value decodes
        # to NaN, and a missing value only does so for columns that contained NaN during fit
        sentinels = slice_data < 0
        for j, cats in enumerate(t.categories_):
            slice_data[:, j] = np.clip(slice_data[:, j], 0, len(cats) - 1)
        slice_data[sentinels] = t.unknown_value if t.handle_unknown == "use_encoded_value" else t.encoded_missing_value
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)

        for i, col in enumerate(t_cols):
            dtype = t.categories_[i].dtype
            if dtype.kind in "iub" and inv_cols[col].isna().any():
                continue  # integer/bool category dtypes cannot represent NaN
            inv_cols[col] = inv_cols[col].astype(dtype)
    elif isinstance(t, OneHotEncoder):
        slice_data = np.clip(slice_data, 0, 1)
        start = 0
        for i, cats in enumerate(t.categories_):
            dropped = t.drop_idx_ is not None and t.drop_idx_[i] is not None
            stop = start + len(cats) - dropped
            block = slice_data[:, start:stop]
            if block.shape[1]:
                strongest = np.argmax(block, axis=1)
                select = np.ones(len(block), dtype=bool) if not dropped else block.max(axis=1) > 0
                block[:] = 0
                block[np.arange(len(block))[select], strongest[select]] = 1
            start = stop
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)

        for i, col in enumerate(t_cols):
            dtype = t.categories_[i].dtype
            if dtype.kind in "iub" and inv_cols[col].isna().any():
                continue  # integer/bool category dtypes cannot represent NaN
            inv_cols[col] = inv_cols[col].astype(dtype)
    elif isinstance(t, FunctionTransformer):
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)
    else:
        msg = f"Unsupported transformer type: {type(t)}"
        raise ValueError(msg)
    return inv_cols


def identify_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify continuous and categorical columns in a DataFrame.

    Args:
        df: DataFrame to analyze

    Returns:
        Tuple containing (continuous_columns, categorical_columns)
    """
    continuous_cols = []
    categorical_cols = []

    for col in df.columns:
        kind = next((kind for prefix, kind in PREFIX_KINDS.items() if col.startswith(prefix.value)), None)
        if kind == "continuous":
            continuous_cols.append(col)
            continue
        if kind == "categorical":
            categorical_cols.append(col)
            continue

        if kind is None:
            log.warning("Column %s does not start with any known prefix. It may not be processed correctly.", col)

        # Use dtype as fallback
        if pd.api.types.is_float_dtype(df[col]):
            continuous_cols.append(col)
        elif pd.api.types.is_bool_dtype(df[col]):
            # Explicitly handle boolean columns as categorical
            categorical_cols.append(col)
        elif df[col].dtype.kind in "iOSU":  # integer, object, string, or Unicode
            categorical_cols.append(col)

    return continuous_cols, categorical_cols


def identify_continuous(df: pd.DataFrame) -> list[str]:
    """Identify columns that were likely processed as continuous features."""
    continuous_cols, _ = identify_column_types(df)
    return continuous_cols


def identify_categorical(df: pd.DataFrame) -> list[str]:
    """Identify columns that were likely processed as categorical features (nominal or ordinal)."""
    _, categorical_cols = identify_column_types(df)
    return categorical_cols


def _infer_dpart_bound(column: pd.Series) -> DPartBound:
    """Infer a JSON-serializable DPart bound from one encoded column."""
    if column.isna().any():
        msg = f"Encoded column {column.name!r} contains missing values; impute or drop them before fitting DPart."
        raise ValueError(msg)

    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        if pd.api.types.is_complex_dtype(column):
            msg = f"Encoded column {column.name!r} has a complex dtype, which DPart does not support."
            raise TypeError(msg)

        lower, upper = float(column.min()), float(column.max())
        if not np.isfinite([lower, upper]).all():
            msg = f"Encoded column {column.name!r} contains non-finite values, which DPart does not support."
            raise ValueError(msg)
        return {"min": lower, "max": upper}

    categories = []
    for value in column.unique():
        category = value.item() if isinstance(value, np.generic) else value
        if not isinstance(category, str | int | float | bool):
            msg = (
                f"Encoded categorical column {column.name!r} contains {type(category).__name__} values, "
                "which cannot be passed to DPart through JSON."
            )
            raise TypeError(msg)
        if isinstance(category, float) and not np.isfinite(category):
            msg = f"Encoded column {column.name!r} contains non-finite values, which DPart does not support."
            raise ValueError(msg)
        categories.append(category)

    all_strings = all(isinstance(value, str) for value in categories)
    all_numbers = all(isinstance(value, int | float | bool) for value in categories)
    if not all_strings and not all_numbers:
        msg = f"Encoded categorical column {column.name!r} mixes strings and numbers, which DPart does not support."
        raise TypeError(msg)
    # sklearn requires numerical OrdinalEncoder categories in numerical order;
    # sorting them by their string form makes values such as 10 precede 2.
    return {"categories": sorted(categories)}


def _prepare_dpart_range(column: pd.Series, bound: DPartBound) -> DPartBound:
    """Validate a numeric bound against its data and make it safe for DPart."""
    if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_complex_dtype(column):
        msg = f"Encoded column {column.name!r} is not real-valued but has numeric DPart bounds."
        raise TypeError(msg)

    lower, upper = float(bound["min"]), float(bound["max"])
    if not np.isfinite([lower, upper]).all() or lower > upper:
        msg = f"Encoded column {column.name!r} has invalid DPart bounds [{lower}, {upper}]."
        raise ValueError(msg)

    values = column.to_numpy(dtype=float)
    outside = (values < lower) | (values > upper)
    if outside.any():
        invalid_values = sorted(np.unique(values[outside]).tolist())
        msg = (
            f"Encoded column {column.name!r} contains values {invalid_values} outside its DPart bounds "
            f"[{lower}, {upper}]; impute or drop missing and unknown values before fitting."
        )
        raise ValueError(msg)

    if lower < upper:
        return {"min": lower, "max": upper}

    # DPart passes bounds to sklearn's MinMaxScaler, which requires a non-empty feature range. We scale
    # the padding so it remains representable for both very small and very large constant values
    padding = max(abs(lower), 1.0) * 1e-8
    padded_upper = lower + padding
    if np.isfinite(padded_upper) and padded_upper > lower:
        return {"min": lower, "max": padded_upper}

    padded_lower = lower - padding
    if np.isfinite(padded_lower) and padded_lower < lower:
        return {"min": padded_lower, "max": upper}

    msg = f"Could not construct finite DPart bounds for constant column {column.name!r}."
    raise ValueError(msg)


def get_bounds_from_preprocessor(
    encoded_data: pd.DataFrame, preprocessor: ColumnTransformer
) -> dict[str, DPartBound]:
    """Extract DPart bounds for the fitted preprocessor's encoded output. """
    output_columns = list(preprocessor.get_feature_names_out())
    if encoded_data.empty:
        msg = "Encoded data is empty; DPart requires at least one row and one column."
        raise ValueError(msg)
    if encoded_data.columns.has_duplicates:
        msg = "Encoded data has duplicate columns, which cannot be mapped to DPart bounds safely."
        raise ValueError(msg)
    if list(encoded_data.columns) != output_columns:
        msg = (
            "Encoded data columns do not match the fitted preprocessor output. "
            f"Expected {output_columns}, got {list(encoded_data.columns)}."
        )
        raise ValueError(msg)

    # We first infer bounds automatically from the encoded data alone
    bounds = {column: _infer_dpart_bound(encoded_data[column]) for column in output_columns}

    # We then refine the bounds based on the fitted preprocessor's transformers
    for name, transformer, _ in preprocessor.transformers_:
        if transformer == "drop":
            continue

        output_cols = output_columns[preprocessor.output_indices_[name]]
        if not output_cols:
            continue

        if isinstance(transformer, MinMaxScaler):
            ranges = [transformer.feature_range] * len(output_cols)
        elif isinstance(transformer, KBinsDiscretizer):
            ranges = [(0, n_bins - 1) for n_bins in transformer.n_bins_]
        elif isinstance(transformer, OneHotEncoder):
            ranges = [(0, 1)] * len(output_cols)
        elif isinstance(transformer, OrdinalEncoder):
            ranges = [(0, len(categories) - 1) for categories in transformer.categories_]
        else:
            continue

        bounds.update(
            {
                column: {"min": float(lower), "max": float(upper)}
                for column, (lower, upper) in zip(output_cols, ranges, strict=True)
            }
        )

    for column, bound in bounds.items():
        if "min" in bound:
            bounds[column] = _prepare_dpart_range(encoded_data[column], bound)

    return bounds
