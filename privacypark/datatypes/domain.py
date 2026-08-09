import json
import logging

from enum import Enum
from typing import Any

import pandas as pd

from attrs import Factory, define, field

from .converters import structure


log = logging.getLogger(__name__)


class FeatureType(str, Enum):
    continuous = "continuous"
    ordinal = "ordinal"
    nominal = "nominal"


class Action(str, Enum):
    warn = "warn"
    error = "error"
    ignore = "ignore"


def _validate_binning(_instance, _attribute, value: int) -> None:
    """Reject a bin count that KBinsDiscretizer would refuse eventually."""
    if value < 2:
        msg = f"'preprocessing.continuous_binning' must be at least 2, got {value}."
        raise ValueError(msg)


@define
class PreprocessingConfig:
    # Warn by default: without a declared order, the encoder falls back to sorted order,
    # which is rarely the intended one
    missing_ordinal_categories: Action = Action.warn
    missing_ordinal_categories_in_data: Action = Action.error
    continuous_binning: int = field(default=32, validator=_validate_binning)


def _no_categories_if_none(value):
    return {} if value is None else value


def validate_features_keys(instance: "DomainConfig", _, value) -> None:
    """Validate that all keys in features_categories exist in features."""
    missing_keys = set(value) - set(instance.features)
    if missing_keys:
        msg = f"Keys {missing_keys} in features_categories are not present in features"
        raise ValueError(msg)


def validate_unique_categories(_instance: "DomainConfig", _, value) -> None:
    """Reject a repeated category, which scikit-learn's OrdinalEncoder will eventually refuse too."""
    for col, categories in value.items():
        items = list(categories)
        if duplicates := sorted({str(c) for c in items if items.count(c) > 1}):
            msg = f"The categories for feature '{col}' repeat {duplicates}; each category must appear once."
            raise ValueError(msg)


def validate_ordinal_categories(instance: "DomainConfig", _, value) -> None:
    """Validate that all ordinal features have categories defined."""
    missing_ordinal_cats = [
        col for col in instance.features if instance.features[col] == FeatureType.ordinal and not value.get(col)
    ]
    if missing_ordinal_cats:
        msg = (
            f"Missing category ordering for ordinal features: {missing_ordinal_cats}. They "
            "will be encoded in lexicographic order. Give each an ordered list in "
            "'features_categories', or set to nominal otherwise."
        )
        if instance.preprocessing.missing_ordinal_categories == Action.error:
            raise ValueError(msg)
        if instance.preprocessing.missing_ordinal_categories == Action.warn:
            log.warning(msg)


def _category_mismatch_message(column: str, categories: list, observed: set) -> str:
    undeclared = sorted(observed - set(categories), key=str)
    absent = [category for category in categories if category not in observed]
    parts = [f"The ordinal categories for feature '{column}' do not match the values in the data."]
    if undeclared:
        parts.append(
            f"Not declared in the configuration: {undeclared}. These encode to an unknown code that "
            "some generators refuse; add them to 'features_categories'."
        )
    if absent:
        parts.append(
            f"Declared but absent from this data: {absent}. That is expected when 'sample_count' draws "
            "a subset; set 'preprocessing.missing_ordinal_categories_in_data' to 'warn' or 'ignore' "
            "to allow it."
        )
    return " ".join(parts)


@define
class DomainConfig:
    """Configuration for a domain.

    Including:
    - features: Maps column names to feature types
    - features_categories: Maps ordinal columns to their ordered categories
    - preprocessing: Configuration options including:
        - missing_ordinal_categories: "warn", "ignore", "error" (default: "warn")
        - missing_ordinal_categories_in_data: "warn", "ignore", "error" (default: "error")
        - continuous_binning: Number of bins for continuous features (default: 32)
    """

    features: dict[str, FeatureType]
    features_categories: dict[str, list[Any]] | None = field(
        default=Factory(dict),
        converter=_no_categories_if_none,
        validator=[validate_features_keys, validate_unique_categories, validate_ordinal_categories],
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

        return structure(data, cls, "domain configuration")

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
                if set(categories) == unique_values:
                    continue

                action = self.preprocessing.missing_ordinal_categories_in_data
                if not unique_values - set(categories) and action == Action.error:
                    # Every observed value declared, so the encoder handles this
                    action = Action.warn

                msg = _category_mismatch_message(col, categories, unique_values)
                if action == Action.error:
                    raise ValueError(msg)
                if action == Action.warn:
                    log.warning(msg)
