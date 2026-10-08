from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pandas as pd

from privacypark.datatypes import DomainConfig
from privacypark.generators.flow import domain_summary_path
from privacypark.generators.preprocessing import domain_rows, domain_summary, transform_data


def encode(df: pd.DataFrame, domain_conf: DomainConfig, *args, **kwargs):
    """Fit on the dataset's domain rows and encode the dataset."""
    return transform_data(df, domain_conf, *args, fit_on=domain_rows(domain_summary(df, domain_conf)), **kwargs)


def write_domain_summary(sample_path: Path, domain_path: Path) -> Path:
    """Write a JSON summary for a sample used as the full dataset and return its path."""
    domain = DomainConfig.from_json_string(domain_path.read_text())
    path = domain_summary_path(sample_path.parent, sample_path.stem.removesuffix(".sample"))
    path.write_text(json.dumps(domain_summary(pd.read_csv(sample_path), domain)), encoding="utf-8")
    return path


# ---- Factory Classes ----


class DataFrameFactory:
    """Factory for creating test DataFrames."""

    @classmethod
    def create(cls, feature_types: dict, n_rows: int = 10, include_nans: bool = False) -> pd.DataFrame:
        """Create DataFrame with specified feature types."""
        rng = np.random.default_rng(42)
        generators = {
            "continuous": lambda: rng.uniform(-10, 10, n_rows),
            "nominal": lambda: rng.choice(["a", "b", "c", "d"], n_rows),
            "ordinal": lambda: rng.choice(["small", "medium", "large"], n_rows),
            "bool": lambda: rng.choice([True, False], n_rows),
        }

        data = {}
        for col_name, feature_type in feature_types.items():
            values = generators[feature_type]()
            if include_nans and feature_type == "continuous":
                values[0] = np.nan
            data[col_name] = values
        return pd.DataFrame(data)

    @classmethod
    def mixed(cls, n_rows: int = 10) -> pd.DataFrame:
        """Create mixed-type DataFrame."""
        return cls.create(
            {
                "continuous": "continuous",
                "ordinal": "ordinal",
                "nominal": "nominal",
                "continuous_with_nan": "continuous",
            },
            n_rows,
            include_nans=True,
        )

    @classmethod
    def edge_case(cls, case_type: str) -> pd.DataFrame:
        """Create edge case DataFrames."""
        return {
            "empty": pd.DataFrame({"a": []}),
            "single_row": pd.DataFrame({"a": [1.0], "b": ["x"]}),
            "single_category": pd.DataFrame({"single_cat": ["same"] * 50}),
            "all_unique": pd.DataFrame({"unique_cat": [f"cat_{i}" for i in range(50)]}),
            "mixed_types": pd.DataFrame({"mixed_cat": [1, "two", 3.0, None, True]}),
            "extreme_values": pd.DataFrame({"extreme_vals": [np.inf, -np.inf, 1e-308, 1e308, np.nan, 0.0]}),
        }[case_type]

    @classmethod
    def with_prefixes(cls) -> pd.DataFrame:
        """Create DataFrame with column prefixes for testing identification."""
        return pd.DataFrame(
            {
                "minmax__numeric": [0.1, 0.2, 0.3],
                "nominal_as_ordinal_auto__cat1": [0, 1, 0],
                "ordinal_manual__cat2": [1, 2, 3],
                "no_prefix_float": [0.5, 0.6, 0.7],
                "no_prefix_int": [1, 2, 3],
                "no_prefix_str": ["x", "y", "z"],
            }
        )


class DomainConfigFactory:
    """Factory for creating test DomainConfig instances."""

    @classmethod
    def create(cls, features: dict, **preprocessing_opts: dict) -> DomainConfig:
        """Create DomainConfig with specified features and preprocessing options."""
        config_dict = {"features": features, "preprocessing": preprocessing_opts}
        return DomainConfig.from_dict(config_dict)

    @classmethod
    def mixed(cls) -> DomainConfig:
        """Create mixed-type config."""
        return cls.create(
            {
                "continuous": "continuous",
                "ordinal": "ordinal",
                "nominal": "nominal",
                "continuous_with_nan": "continuous",
            }
        )

    @classmethod
    def ordinal(cls) -> DomainConfig:
        """Create ordinal-focused config."""
        return DomainConfig.from_dict(
            {
                "features": {"size": "ordinal", "quality": "ordinal"},
                "features_categories": {
                    "size": ["small", "medium", "large"],
                    "quality": ["low", "medium", "high", "premium"],
                },
                "preprocessing": {
                    "missing_ordinal_categories": "ignore",
                    "missing_ordinal_categories_in_data": "ignore",
                },
            }
        )
