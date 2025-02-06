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


log = logging.getLogger(__name__)


def make_preprocessor_from_domain_config(domain_conf: dict) -> ColumnTransformer:
    """
    Creates a column transformer preprocessor based on the provided domain configuration.

    Parameters:
        domain_conf (dict): A dictionary containing a "features" key, where the value is a dictionary that maps
                            column names to their corresponding feature types (e.g., "continuous", "ordinal", "nominal").

    Returns:
        ColumnTransformer: A column transformer that applies the following preprocessing steps:
                             - Applies MinMaxScaler to columns marked as "continuous".
                             - Applies OrdinalEncoder to columns marked as "ordinal".
                             - Applies LabelEncoder to columns marked as "nominal".
                             - Leaves all other columns untouched (passthrough).
    """
    features = (domain_conf or {}).get("features", {})
    if not features:
        msg = "The domain configuration must be a dictionary with a 'features' key."
        raise ValueError(msg)

    valid_types = {"continuous", "ordinal", "nominal"}
    if not all(feat in valid_types for feat in features.values()):
        msg = f"Invalid feature types in domain configuration. Expected: {valid_types}. Received: {features}."
        raise ValueError(msg)


    continuous_cols = [col for col, feat in features.items() if feat == "continuous"]
    ordinal_cols = [col for col, feat in features.items() if feat == "ordinal"]

    _nominal_encoder = domain_conf.get("preprocessing", {}).get("nominal_encoder", "OneHotEncoder")
    if _nominal_encoder == "OneHotEncoder":
        nominal_cols = [col for col, feat in features.items() if feat == "nominal"]
    elif _nominal_encoder == "OrdinalEncoder":
        nominal_cols = []
        ordinal_cols += [col for col, feat in features.items() if feat == "nominal"]
    else:
        msg = f"Invalid nominal encoder: {_nominal_encoder} in domain configuration."
        raise ValueError(msg)

    transformers = []
    if continuous_cols:
        transformers.append(("minmax", MinMaxScaler(), continuous_cols))
    if ordinal_cols:
        encoder = OrdinalEncoder(dtype=np.uint8, handle_unknown="use_encoded_value", unknown_value=-1)
        transformers.append(("ordinal", encoder, ordinal_cols))
    if nominal_cols:
        transformers.append(("onehot", OneHotEncoder(dtype=np.uint8, drop="first", handle_unknown="ignore"), nominal_cols))
    return ColumnTransformer(transformers, remainder="passthrough")


def transform_data(df: pd.DataFrame, domain_conf: dict) -> tuple[pd.DataFrame, ColumnTransformer]:
    if not isinstance(domain_conf, dict) or not isinstance(domain_conf.get("features"), dict):
        msg = f"The domain configuration must be provided as a dictionary. Received: {domain_conf} (type: {type(domain_conf).__name__})."
        raise ValueError(msg)

    if df.shape[0] == 0:
        msg = "The provided DataFrame is empty and cannot be transformed by ColumnTransformer."
        raise ValueError(msg)

    df_columns = set(df.columns)
    domain_columns = set(domain_conf.get("features", {}).keys())
    if df_columns != domain_columns:
        msg = (
            f"The domain configuration ({len(domain_columns)} features) and DataFrame columns ({len(df_columns)}) do not match."
            f" Mismatched columns: {df_columns.symmetric_difference(domain_columns)}."
        )
        if df_columns - domain_columns:
            msg += f" The following features are missing in the domain configuration: {df_columns - domain_columns}."
        if domain_columns - df_columns:
            msg += f" The following features are missing in the DataFrame: {domain_columns - df_columns}."
        raise ValueError(msg)

    processor = make_preprocessor_from_domain_config(domain_conf)
    preprocessed_arr = processor.fit_transform(df)
    if scipy.sparse.issparse(preprocessed_arr):
        preprocessed_arr = preprocessed_arr.toarray()

    preprocessed_df = pd.DataFrame(preprocessed_arr, columns=processor.get_feature_names_out(), index=df.index)

    for col in preprocessed_df.columns:
        dt = np.dtype("uint8") if col.startswith(("onehotencoder__", "ordinalencoder__")) else np.dtype("float64")
        preprocessed_df[col] = preprocessed_df[col].astype(dt)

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
