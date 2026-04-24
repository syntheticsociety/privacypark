import logging

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OneHotEncoder, OrdinalEncoder

from privacypark.datatypes import DomainConfig


log = logging.getLogger(__name__)


# Define structured column naming conventions
class ColumnType:
    CONTINUOUS = "continuous"
    CATEGORICAL = "categorical"
    NOMINAL = "nominal"
    ORDINAL = "ordinal"
    PASSTHROUGH = "passthrough"


class TransformType:
    MINMAX = "minmax"
    KBIN = "kbin"
    ONEHOT = "nominal_onehot"
    ORDINAL = "ordinal"
    NOMINAL_AS_ORDINAL = "nominal_as_ordinal"
    PASSTHROUGH = "passthrough"
    PASSTHROUGH_EXTRA = "passthrough_extra"


def make_preprocessor_from_domain_config(
    domain_conf: DomainConfig, nominal_encoder: str, continuous_encoder: str
) -> ColumnTransformer:
    """Creates a column transformer preprocessor based on the provided domain configuration.

    Args:
        domain_conf (DomainConfig): The domain configuration object that specifies the features and their types.
        nominal_encoder (str): Specifies how to encode nominal features. Must be one of
                               'passthrough', 'OneHotEncoder', or 'OrdinalEncoder'.
        continuous_encoder (str): Specifies how to encode continuous features. Must be one of
                                  'minmax' or 'kbin', where 'kbin' uses KBinsDiscretizer to discretize the data.

    Returns:
        ColumnTransformer: Preprocessor that applies:
            - MinMaxScaler or KBinsDiscretizer to continuous columns
            - OrdinalEncoder to ordinal columns (manual and auto)
            - OneHotEncoder/OrdinalEncoder to nominal columns
            - Passthrough for any remaining columns not caught by the above.
    """
    if nominal_encoder not in ("passthrough", "OneHotEncoder", "OrdinalEncoder"):
        msg = f"Nominal encoder must be 'passthrough', 'OneHotEncoder', or 'OrdinalEncoder', but got {nominal_encoder}."
        raise ValueError(msg)
    if continuous_encoder not in ("minmax", "kbin"):
        msg = f"Continuous encoder must be 'minmax' or 'kbin', but got {continuous_encoder}."
        raise ValueError(msg)

    transformers = []

    # Continuous columns
    continuous_cols = [col for col, feat in domain_conf.features.items() if feat == "continuous"]
    if continuous_cols:
        if continuous_encoder == "minmax":
            transformers.append((TransformType.MINMAX, MinMaxScaler(), continuous_cols))
        else:  # continuous_encoder == "kbin"
            n_bins = domain_conf.preprocessing.continuous_binning
            transformers.append(
                (
                    TransformType.KBIN,
                    KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="uniform"),
                    continuous_cols,
                )
            )

    def add_ordinal_transformers(transformer_name, columns, features_order):
        manual_ordinal_cols = [col for col in columns if col in features_order]
        auto_ordinal_cols = [col for col in columns if col not in features_order]

        if manual_ordinal_cols:
            manual_categories = [features_order[col] for col in manual_ordinal_cols]
            encoder_manual = OrdinalEncoder(
                categories=manual_categories, dtype=int, handle_unknown="use_encoded_value", unknown_value=-1
            )
            transformers.append((f"{transformer_name}_manual", encoder_manual, manual_ordinal_cols))
        if auto_ordinal_cols:
            encoder_auto = OrdinalEncoder(
                categories="auto", dtype=int, handle_unknown="use_encoded_value", unknown_value=-1
            )
            transformers.append((f"{transformer_name}_auto", encoder_auto, auto_ordinal_cols))

    # Ordinal columns
    ordinal_cols = [col for col, feat in domain_conf.features.items() if feat == "ordinal"]
    add_ordinal_transformers(TransformType.ORDINAL, ordinal_cols, domain_conf.features_categories)

    # Nominal columns
    nominal_cols = [col for col, feat in domain_conf.features.items() if feat == "nominal"]
    if nominal_cols:
        if nominal_encoder == "OneHotEncoder":
            encoder_nominal = OneHotEncoder(dtype=int, drop="first", handle_unknown="ignore", sparse_output=False)
            transformers.append((TransformType.ONEHOT, encoder_nominal, nominal_cols))
        elif nominal_encoder == "OrdinalEncoder":
            add_ordinal_transformers(TransformType.NOMINAL_AS_ORDINAL, nominal_cols, domain_conf.features_categories)
        else:  # passthrough
            transformers.append((TransformType.PASSTHROUGH, "passthrough", nominal_cols))

    # Ensure any column not caught by continuous, ordinal, or nominal goes through a passthrough.
    processed_cols = set(continuous_cols) | set(ordinal_cols) | set(nominal_cols)
    all_cols = list(domain_conf.features.keys())
    leftover_cols = [col for col in all_cols if col not in processed_cols]
    if leftover_cols:
        transformers.append((TransformType.PASSTHROUGH_EXTRA, "passthrough", leftover_cols))

    # When all columns are explicitly handled, set remainder to "drop"
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    preprocessor.set_output(transform="pandas")
    return preprocessor


def transform_data(
    df: pd.DataFrame, domain_conf: DomainConfig, nominal_encoder: str, continuous_encoder: str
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
    preprocessed_df.convert_dtypes()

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
    if not isinstance(data, pd.DataFrame):
        msg = "The data to be inverted from a ColumnTransformer must be a Pandas DataFrame."
        msg += f" Got {type(data)} instead."
        raise TypeError(msg)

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
    elif isinstance(t, OrdinalEncoder | OneHotEncoder):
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


CONTINUOUS_PREFIXES = (TransformType.MINMAX,)
CATEGORICAL_PREFIXES = (
    TransformType.KBIN,
    TransformType.ONEHOT,
    TransformType.ORDINAL,
    TransformType.NOMINAL_AS_ORDINAL,
)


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

        if not col.startswith((TransformType.PASSTHROUGH, TransformType.PASSTHROUGH_EXTRA)):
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
    bounds = {}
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
                log.warning(f"Unknown transformer type {type(transformer)}, inferring bounds from data")
                output_data = preprocessor.transform(data)[:, slice_obj]

                for i, col in enumerate(output_cols):
                    col_min, col_max = np.nanmin(output_data[:, i]), np.nanmax(output_data[:, i])
                    col_range = max(col_max - col_min, MIN_RANGE)
                    bounds[col] = {"min": float(col_min), "max": float(col_min + col_range)}

    return bounds
