"""CTAB-GAN helper logic extracted from the actor implementation."""

import logging

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


def infer_column_types(
    df: pd.DataFrame,
    mixed_high_frequency_threshold: float = 0.05,
    mixed_mode_max_ratio: float = 0.5,
    cat_min_unique_threshold: int = 50,
    continuous_as_general: bool = False,
    *,
    mixed_min_rows: int = 10,
) -> dict[str, list[int] | dict[int, list[float]]]:
    """Infer CTAB-GAN column groups from an encoded dataframe."""
    categorical: list[int] = []
    mixed: dict[int, list[float]] = {}
    general: list[int] = []
    non_categorical: list[int] = []

    log.debug("Column dtypes before CTAB-GAN inference:\n%s", df.dtypes)

    for index, column_name in enumerate(df.columns):
        column = df[column_name]
        unique_count = column.nunique()
        is_numeric = pd.api.types.is_numeric_dtype(column)
        is_integer = pd.api.types.is_integer_dtype(column) or (
            is_numeric and np.all(column.dropna() == column.dropna().astype(int))
        )

        if not is_numeric or (is_integer and unique_count <= cat_min_unique_threshold):
            categorical.append(index)
            continue

        value_counts = column.value_counts(normalize=True)
        modes = value_counts[value_counts > mixed_high_frequency_threshold].index.tolist()
        if modes and len(modes) < unique_count * mixed_mode_max_ratio:
            remaining = (~column.isin(modes)).sum()
            if remaining >= mixed_min_rows:
                mixed[index] = modes
                continue
            log.info(
                "Column %s has only %d row(s) outside its %d mode(s); describing it as continuous "
                "rather than mixed, which CTAB-GAN could not fit.",
                column_name,
                remaining,
                len(modes),
            )

        if is_integer and unique_count > cat_min_unique_threshold:
            categorical.append(index)
            non_categorical.append(index)
            continue

        if continuous_as_general:
            general.append(index)

    log.info(
        "CTAB-GAN inference complete: %d categorical, %d mixed, %d general, %d non-categorical",
        len(categorical),
        len(mixed),
        len(general),
        len(non_categorical),
    )

    return {
        "categorical": categorical,
        "mixed": mixed,
        "general": general,
        "non_categorical": non_categorical,
    }
