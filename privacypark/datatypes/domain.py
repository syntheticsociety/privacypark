import json
import logging

from enum import Enum
from typing import Any

import pandas as pd

from attrs import Factory, define, field
from cattrs.preconf.json import make_converter


log = logging.getLogger(__name__)


class FeatureType(str, Enum):
    continuous = "continuous"
    ordinal = "ordinal"
    nominal = "nominal"


class Action(str, Enum):
    warn = "warn"
    error = "error"
    ignore = "ignore"


@define
class PreprocessingConfig:
    missing_ordinal_categories: Action = Action.ignore
    missing_ordinal_categories_in_data: Action = Action.error
    continuous_binning: int = 32


def _no_categories_if_none(value):
    return {} if value is None else value


def validate_features_keys(instance: "DomainConfig", _, value) -> None:
    """Validate that all keys in features_categories exist in features."""
    missing_keys = set(value) - set(instance.features)
    if missing_keys:
        msg = f"Keys {missing_keys} in features_categories are not present in features"
        raise ValueError(msg)


def validate_ordinal_categories(instance: "DomainConfig", _, value) -> None:
    """Validate that all ordinal features have categories defined."""
    missing_ordinal_cats = [
        col for col in instance.features if instance.features[col] == FeatureType.ordinal and col not in value
    ]
    if missing_ordinal_cats:
        msg = (
            f"Missing category ordering for ordinal features: {missing_ordinal_cats}. "
            "Ensure you provide an ordered list of categories for proper ordinal encoding."
        )
        if instance.preprocessing.missing_ordinal_categories == Action.error:
            raise ValueError(msg)
        if instance.preprocessing.missing_ordinal_categories == Action.warn:
            log.warning(msg)


@define
class DomainConfig:
    """Configuration for a domain.

    Including:
    - features: Maps column names to feature types
    - features_categories: Maps ordinal columns to their ordered categories
    - preprocessing: Configuration options including:
        - missing_ordinal_categories: "warn", "ignore", "error" (default: "ignore")
        - missing_ordinal_categories_in_data: "warn", "ignore", "error" (default: "error")
        - continuous_binning: Number of bins for continuous features (default: 32)
    """

    features: dict[str, FeatureType]
    features_categories: dict[str, list[Any]] | None = field(
        default=Factory(dict),
        converter=_no_categories_if_none,
        validator=[validate_features_keys, validate_ordinal_categories],
    )
    preprocessing: PreprocessingConfig = Factory(PreprocessingConfig)

    @classmethod
    def from_json_string(cls, string: str) -> "DomainConfig":
        """Load a DomainConfig from a JSON string."""
        return cls.from_dict(json.loads(string))

    @classmethod
    def from_dict(cls, data: dict) -> "DomainConfig":
        """Load a DomainConfig from a dictionary."""
        if not isinstance(data, dict):
            msg = f"A domain configuration must be a JSON object with a 'features' key, got {type(data).__name__}."
            raise TypeError(msg)
        for key in ("features", "preprocessing"):
            if key in data and data[key] is None:
                msg = f"The '{key}' key of a domain configuration cannot be null; omit it or provide an object."
                raise ValueError(msg)
        if "features" not in data:
            msg = "A domain configuration must define a 'features' object mapping column names to feature types."
            raise ValueError(msg)

        converter = make_converter()
        return converter.structure(data, cls)

    def validate_dataset(self, df: pd.DataFrame) -> None:
        """Check that the columns in the DataFrame match the features in the domain configuration."""
        df_columns = set(df.columns)
        domain_columns = set(self.features.keys())
        if df_columns != domain_columns:
            msg = (
                f"The domain configuration ({len(domain_columns)} features) and DataFrame columns ({len(df_columns)}) "
                f"do not match. Mismatched columns: {df_columns.symmetric_difference(domain_columns)}."
            )
            if df_columns - domain_columns:
                msg += f" The following features are missing in the configuration: {df_columns - domain_columns}."
            if domain_columns - df_columns:
                msg += f" The following features are missing in the DataFrame: {domain_columns - df_columns}."
            raise ValueError(msg)

        if self.features_categories:
            for col, categories in self.features_categories.items():
                # We do not use .unique() here, it misses values that sklearn's encoders would treat as unknown
                unique_values = set(df[col].dropna().tolist())
                if set(categories) != unique_values:
                    msg = (
                        f"The ordinal categories for feature '{col}' in the domain configuration "
                        f"do not match the unique values in the DataFrame. "
                        f"Domain categories: {categories}, DataFrame unique values: {unique_values}."
                    )
                    if self.preprocessing.missing_ordinal_categories_in_data == Action.warn:
                        log.warning(msg)
                    elif self.preprocessing.missing_ordinal_categories_in_data == Action.ignore:
                        continue
                    else:
                        raise ValueError(msg)
