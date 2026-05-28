from __future__ import annotations

import logging
import sys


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
        elif encode_categorical and pd.api.types.is_object_dtype(dtype):
            df[col] = pd.Categorical(series).codes
    return df


class Prefixes(StrEnum):
    MINMAX = "minmax"
    KBIN = "kbin"
    ONEHOT = "nominal_onehot"
    ORDINAL = "ordinal"
    NOMINAL_AS_ORDINAL = "nominal_as_ordinal"
    PASSTHROUGH = "passthrough"
    PASSTHROUGH_EXTRA = "passthrough_extra"


CONTINUOUS_PREFIXES: tuple[str, ...] = (
    Prefixes.MINMAX.value,
    Prefixes.KBIN.value,
)

CATEGORICAL_PREFIXES: tuple[str, ...] = (
    Prefixes.ONEHOT.value,
    Prefixes.ORDINAL.value,
    Prefixes.NOMINAL_AS_ORDINAL.value,
)

PASSTHROUGH_PREFIXES: tuple[str, ...] = (
    Prefixes.PASSTHROUGH.value,
    Prefixes.PASSTHROUGH_EXTRA.value,
)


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
                    KBinsDiscretizer(
                        n_bins=domain_conf.preprocessing.continuous_binning, encode="ordinal", strategy="uniform"
                    ),
                    continuous_cols,
                )
            )
        elif continuous_encoder == "passthrough":
            transformers.append((Prefixes.PASSTHROUGH_EXTRA.value, "passthrough", continuous_cols))

    if ordinal_cols:
        if domain_conf.features_categories is None:
            msg = "Ordinal features require features_categories to be set in the domain config"
            raise ValueError(msg)
        ordinal_categories = [domain_conf.features_categories[col] for col in ordinal_cols]

        transformers.append(
            (
                Prefixes.ORDINAL.value,
                OrdinalEncoder(
                    categories=ordinal_categories,
                    dtype=int,
                ),
                ordinal_cols,
            )
        )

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
            transformers.append(
                (
                    Prefixes.NOMINAL_AS_ORDINAL.value,
                    OrdinalEncoder(categories="auto", dtype=int),
                    nominal_cols,
                )
            )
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
    preprocessed_df = preprocessed_df.convert_dtypes()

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
        # For KBinsDiscretizer (used in "kbin" mode), we round the bin values and then invert.
        slice_data = np.round(slice_data).astype(int)
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)
    elif isinstance(t, MinMaxScaler):
        slice_data = np.clip(slice_data, *t.feature_range)
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)
    elif isinstance(t, (OrdinalEncoder, OneHotEncoder)):
        # Clip the data to the number of categories if OrdinalEncoder or OneHotEncoder was used
        for j, cats in enumerate(t.categories_):
            slice_data[:, j] = np.clip(slice_data[:, j], 0, len(cats) - 1)
            # And round to the nearest integer
        slice_data = np.round(slice_data).astype(int)
        inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)

        for i, col in enumerate(t_cols):
            inv_cols[col] = inv_cols[col].astype(t.categories_[i].dtype)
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
        # Check by prefix
        if col.startswith(CONTINUOUS_PREFIXES):
            continuous_cols.append(col)
            continue
        if col.startswith(CATEGORICAL_PREFIXES):
            categorical_cols.append(col)
            continue

        if not col.startswith(PASSTHROUGH_PREFIXES):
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


def get_bounds_from_preprocessor(
    data: pd.DataFrame, preprocessor: ColumnTransformer
) -> dict[str, dict[str, float | list]]:
    """Extract DP bounds for dpart from a fitted ColumnTransformer."""
    bounds: dict[str, dict[str, float | list]] = {}
    MIN_RANGE = 1e-8

    for name, transformer, feature_names in preprocessor.transformers_:
        if transformer == "drop" or not feature_names:
            continue

        # Get the output column names for this transformer
        slice_obj = preprocessor.output_indices_[name]
        output_cols = preprocessor.get_feature_names_out()[slice_obj]

        match transformer:
            case "passthrough":  # Passthrough columns - infer bounds from data
                for orig_col, out_col in zip(feature_names, output_cols, strict=False):
                    col_data = data[orig_col].dropna()
                    if pd.api.types.is_numeric_dtype(col_data):
                        col_min, col_max = col_data.min(), col_data.max()
                        col_range = max(col_max - col_min, MIN_RANGE)
                        bounds[out_col] = {"min": float(col_min), "max": float(col_min + col_range)}
                    else:
                        bounds[out_col] = {"categories": sorted(col_data.astype(str).unique())}

            case MinMaxScaler():  # MinMax transformed columns are always [0, 1]
                for col in output_cols:
                    bounds[col] = {"min": 0.0, "max": 1.0}

            case KBinsDiscretizer():  # Discretized columns are ordinal integers [0, n_bins-1]
                n_bins = transformer.n_bins_[0] if hasattr(transformer, "n_bins_") else transformer.n_bins
                for col in output_cols:
                    bounds[col] = {"min": 0.0, "max": float(n_bins - 1)}

            case OneHotEncoder():
                # One-hot encoded columns are binary [0, 1]
                for col in output_cols:
                    bounds[col] = {"min": 0.0, "max": 1.0}

            case OrdinalEncoder():
                # Ordinal encoded columns are integers [0, n_categories-1]
                for i, col in enumerate(output_cols):
                    bounds[col] = {"min": 0.0, "max": float(len(transformer.categories_[i]) - 1)}

            case _:
                # Unknown transformer - try to infer from output data
                log.warning("Unknown transformer type %s, inferring bounds from data", type(transformer))
                transformed = np.asarray(preprocessor.transform(data))
                output_data = transformed[:, slice_obj]

                for i, col in enumerate(output_cols):
                    col_min, col_max = np.nanmin(output_data[:, i]), np.nanmax(output_data[:, i])
                    col_range = max(col_max - col_min, MIN_RANGE)
                    bounds[col] = {"min": float(col_min), "max": float(col_min + col_range)}

    return bounds
