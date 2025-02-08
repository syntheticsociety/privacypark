import logging

import numpy as np
import pandas as pd
import scipy
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
)

from privacypark.datatypes.domain_config import DomainConfig


log = logging.getLogger(__name__)


def make_preprocessor_from_domain_config(domain_conf: DomainConfig) -> ColumnTransformer:
    """Creates a column transformer preprocessor based on the provided domain configuration.

    Args:
        domain_conf (DomainConfig): The domain configuration object that specifies the features and their types.

    Returns:
        ColumnTransformer: Preprocessor that applies:
            - MinMaxScaler to continuous columns
            - OrdinalEncoder to ordinal columns
            - OneHotEncoder/OrdinalEncoder to nominal columns
            - Passthrough for other columns
    """

    # Extract preprocessing options
    preprocessing_conf = domain_conf.preprocessing
    _nominal_encoder = preprocessing_conf.nominal_encoder
    _missing_ordinal_categories = preprocessing_conf.missing_ordinal_categories

    # Get features by type
    continuous_cols = [col for col, feat in domain_conf.features.items() if feat == "continuous"]
    ordinal_cols = [col for col, feat in domain_conf.features.items() if feat == "ordinal"]

    # Handle nominal encoder choice
    if _nominal_encoder == "OneHotEncoder":
        nominal_cols = [col for col, feat in domain_conf.features.items() if feat == "nominal"]
    elif _nominal_encoder == "OrdinalEncoder":
        nominal_cols = []
        ordinal_cols += [col for col, feat in domain_conf.features.items() if feat == "nominal"]


    # Create transformers
    transformers = []
    if continuous_cols:
        transformers.append(("minmax", MinMaxScaler(), continuous_cols))

    features_order = domain_conf.features_ordinal_categories
    manual_cols = [col for col in ordinal_cols if col in features_order]
    auto_cols = [col for col in ordinal_cols if col not in features_order]
    if manual_cols:
        manual_categories = [features_order[col] for col in manual_cols]
        encoder_manual = OrdinalEncoder(
            categories=manual_categories,
            dtype=int,
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
        transformers.append(("ordinal_manual", encoder_manual, manual_cols))
    if auto_cols:
        encoder_auto = OrdinalEncoder(
            categories="auto",
            dtype=int,
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
        transformers.append(("ordinal_auto", encoder_auto, auto_cols))

    if nominal_cols:
        transformers.append(
            ("onehot", OneHotEncoder(dtype=int, drop="first", handle_unknown="ignore"), nominal_cols)
        )

    return ColumnTransformer(transformers, remainder="passthrough")


def transform_data(df: pd.DataFrame, domain_conf: DomainConfig) -> tuple[pd.DataFrame, ColumnTransformer]:
    if df.shape[0] == 0:
        msg = "The provided DataFrame is empty and cannot be transformed by ColumnTransformer."
        raise ValueError(msg)

    check_overlap_dataset_domain(df, domain_conf)

    processor = make_preprocessor_from_domain_config(domain_conf)
    preprocessed_arr = processor.fit_transform(df)
    if scipy.sparse.issparse(preprocessed_arr):
        preprocessed_arr = preprocessed_arr.toarray()

    preprocessed_df = pd.DataFrame(preprocessed_arr, columns=processor.get_feature_names_out(), index=df.index)
    preprocessed_df.convert_dtypes()

    return preprocessed_df, processor


def check_overlap_dataset_domain(df: pd.DataFrame, domain_conf: DomainConfig) -> None:
    df_columns = set(df.columns)
    domain_columns = set(domain_conf.features.keys())
    if df_columns != domain_columns:
        msg = (
            f"The domain configuration ({len(domain_columns)} features) and DataFrame columns "
            f"({len(df_columns)}) do not match. Mismatched columns: {df_columns.symmetric_difference(domain_columns)}."
        )
        if df_columns - domain_columns:
            msg += f" The following features are missing in the domain configuration: {df_columns - domain_columns}."
        if domain_columns - df_columns:
            msg += f" The following features are missing in the DataFrame: {domain_columns - df_columns}."
        raise ValueError(msg)

    if domain_conf.features_ordinal_categories:
        for col, categories in domain_conf.features_ordinal_categories.items():
            unique_values = df[col].unique()
            if set(categories) != set(unique_values):
                msg = (
                    f"The ordinal categories for feature '{col}' in the domain configuration "
                    f"do not match the unique values in the DataFrame. "
                    f"Domain categories: {categories}, DataFrame unique values: {unique_values}."
                )
                raise ValueError(msg)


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

        if t == "passthrough":
            inv_cols = pd.DataFrame(data.iloc[:, t_indices].values, columns=t_cols, index=data.index)
        else:
            slice_data = data.iloc[:, t_indices].to_numpy()
            # Clip the data to th feature range if MinMaxScaler was used
            if hasattr(t, "feature_range"):
                slice_data = np.clip(slice_data, *t.feature_range)
            # Clip the data to the number of categories if OrdinalEncoder was used
            if hasattr(t, "categories_"):
                for j, cats in enumerate(t.categories_):
                    slice_data[:, j] = np.clip(slice_data[:, j], 0, len(cats) - 1)
                # And round to the nearest integer
                slice_data = np.round(slice_data).astype(int)

            inv_cols = pd.DataFrame(t.inverse_transform(slice_data), columns=t_cols, index=data.index)

            if isinstance(t, OrdinalEncoder | OneHotEncoder):
                for i, col in enumerate(t_cols):
                    inv_cols[col] = inv_cols[col].astype(t.categories_[i].dtype)

        if set(inv_cols.columns).issubset(inv_data.columns):
            inv_data[inv_cols.columns] = inv_cols
        else:
            inv_data = pd.concat([inv_data, inv_cols], axis=1)

    return inv_data[processor.feature_names_in_]
