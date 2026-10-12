from __future__ import annotations

import json
import logging
import math

from enum import Enum
from itertools import pairwise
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


def _empty_if_none(value):
    return {} if value is None else value


def validate_features_keys(instance: DomainConfig, attribute, value) -> None:
    """Check that column names in categories, bounds, or bin edges are listed in ``features``."""
    missing_keys = set(value) - set(instance.features)
    if missing_keys:
        msg = f"{attribute.name} contains column names not listed in 'features': {missing_keys}."
        raise ValueError(msg)


def validate_continuous_keys(instance: DomainConfig, attribute, value) -> None:
    """Allow bounds and bin edges only for columns marked as continuous."""
    if offending := sorted(col for col in value if instance.features[col] != FeatureType.continuous):
        msg = f"{attribute.name} only supports continuous columns, but these columns have other types: {offending}."
        raise ValueError(msg)


def validate_bound_pairs(_instance: DomainConfig, _, value) -> None:
    """Check that bounds are finite, increasing, and not too large."""
    for col, bounds in value.items():
        if len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] >= bounds[1]:
            msg = f"Bounds for column '{col}' must be [min, max], with min < max and no NaN or infinite values. Got {bounds}."
            raise ValueError(msg)
        if not math.isfinite(bounds[1] - bounds[0]):
            msg = (
                f"The difference between the bounds for column '{col}' is too large to represent: {bounds}. "
                "Scale down the bounds and data."
            )
            raise ValueError(msg)


def validate_bin_edges(instance: DomainConfig, _, value) -> None:
    """Check that bin edges are finite, increasing, and match any bounds set for the column."""
    for col, edges in value.items():
        if len(edges) < 2 or not all(map(math.isfinite, edges)) or any(a >= b for a, b in pairwise(edges)):
            msg = (
                f"Bin edges for column '{col}' must contain at least two numbers in strictly increasing order, "
                f"with no NaN or infinite values. Got {edges}."
            )
            raise ValueError(msg)
        if not math.isfinite(edges[-1] - edges[0]):
            msg = (
                f"The difference between the first and last bin edges for column '{col}' is too large to represent: "
                f"{edges}. Scale down the edges and data."
            )
            raise ValueError(msg)
        bounds = instance.features_bounds.get(col)
        if bounds is not None and [edges[0], edges[-1]] != list(bounds):
            msg = f"The first and last bin edges for column '{col}' must match its bounds {bounds}. Got {edges}."
            raise ValueError(msg)


def validate_unique_categories(_instance: DomainConfig, _, value) -> None:
    """Reject duplicate categories within a column."""
    for col, categories in value.items():
        items = list(categories)
        if duplicates := sorted({str(c) for c in items if items.count(c) > 1}):
            msg = f"The categories for feature '{col}' repeat {duplicates}; each category must appear once."
            raise ValueError(msg)


def validate_ordinal_categories(instance: DomainConfig, _, value) -> None:
    """Check that each ordinal column has an ordered category list."""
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

    Specifies column types, categories, continuous ranges, and encoding options."""

    features: dict[str, FeatureType]
    features_categories: dict[str, list[Any]] = field(
        default=Factory(dict),
        converter=_empty_if_none,
        validator=[validate_features_keys, validate_unique_categories, validate_ordinal_categories],
    )
    # Use these [min, max] bounds instead of the smallest and largest values in the data
    features_bounds: dict[str, list[float]] = field(
        default=Factory(dict),
        converter=_empty_if_none,
        validator=[validate_features_keys, validate_continuous_keys, validate_bound_pairs],
    )
    # Use these bin edges instead of evenly spaced bins when continuous_encoder is 'kbin'
    features_bin_edges: dict[str, list[float]] = field(
        default=Factory(dict),
        converter=_empty_if_none,
        validator=[validate_features_keys, validate_continuous_keys, validate_bin_edges],
    )
    preprocessing: PreprocessingConfig = Factory(PreprocessingConfig)

    def declared_bounds(self) -> dict[str, tuple[float, float]]:
        """Return configured bounds, or the first and last bin edges if no bounds are set."""
        ranges = {col: (edges[0], edges[-1]) for col, edges in self.features_bin_edges.items()}
        return ranges | {col: (lower, upper) for col, (lower, upper) in self.features_bounds.items()}

    def validate_bounds(self, df: pd.DataFrame) -> None:
        """Reject data values outside the configured range of a continuous column."""
        for col, (lower, upper) in self.declared_bounds().items():
            values = pd.to_numeric(df[col], errors="coerce")
            outside = sorted(set(values[(values < lower) | (values > upper)].tolist()))
            if outside:
                msg = (
                    f"Column '{col}' has values outside its configured range [{lower}, {upper}]: "
                    f"{outside[:5]}{', ...' if len(outside) > 5 else ''}. Widen 'features_bounds' "
                    "or the first and last 'features_bin_edges' to include these values, or drop these rows."
                )
                raise ValueError(msg)

    @classmethod
    def from_json_string(cls, string: str) -> DomainConfig:
        """Load a DomainConfig from a JSON string."""
        return cls.from_dict(json.loads(string))

    @classmethod
    def from_dict(cls, data: dict) -> DomainConfig:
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

        self.validate_bounds(df)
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
