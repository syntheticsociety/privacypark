from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pandas as pd

from hypothesis import strategies as st

from privacypark.datatypes import DomainConfig
from privacypark.generators.flow import domain_summary_path
from privacypark.generators.preprocessing import domain_summary, transform_data


def encode(df: pd.DataFrame, domain_conf: DomainConfig, *args, **kwargs):
    """Fit on the dataset's domain rows and encode the dataset."""
    return transform_data(df, domain_conf, *args, summary=domain_summary(df, domain_conf), **kwargs)


def write_domain_summary(sample_path: Path, domain_path: Path) -> Path:
    """Write a JSON summary for a sample used as the full dataset and return its path."""
    domain = DomainConfig.from_json_string(domain_path.read_text())
    path = domain_summary_path(sample_path.parent, sample_path.stem.removesuffix(".sample"))
    path.write_text(json.dumps(domain_summary(pd.read_csv(sample_path), domain)), encoding="utf-8")
    return path


@st.composite
def preprocessing_cases(draw: st.DrawFn) -> tuple[pd.DataFrame, DomainConfig]:
    """Generate data and matching domains with observed values in every column."""
    row_count = draw(st.integers(1, 20))
    names = draw(
        st.lists(
            st.text(alphabet="abcxyz012 ._-@#é字符", min_size=1, max_size=12),
            min_size=1,
            max_size=6,
            unique=True,
        )
    )
    features = {}
    categories = {}
    columns = {}
    for name in names:
        feature = draw(st.sampled_from(["continuous", "nominal", "ordinal"]))
        features[name] = feature
        if feature == "continuous":
            # Float32 values span wide ranges without relying on near-equal float64 bin edges.
            elements = st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False, width=32)
            dtype = draw(st.sampled_from(["float64", "Float64"]))
        else:
            labels = st.one_of(
                st.sampled_from(["", "001", "1000", "é", "字符", "with spaces", "a__b"]),
                st.text(alphabet="abcxyz012 ._-é字符", max_size=12),
            )
            if feature == "nominal":
                labels = draw(st.sampled_from([labels, st.integers(-1000, 1000), st.booleans()]))
            ordered = draw(st.lists(labels, min_size=1, max_size=50, unique=True))
            if feature == "ordinal" or draw(st.booleans()):
                categories[name] = ordered
            elements = st.sampled_from(ordered)
            dtype = "object"
        values = draw(st.lists(elements, min_size=row_count, max_size=row_count))
        missing = draw(st.sets(st.integers(0, row_count - 1), max_size=row_count - 1))
        columns[name] = pd.Series([np.nan if i in missing else value for i, value in enumerate(values)], dtype=dtype)

    frame = pd.DataFrame(columns)
    start = draw(st.integers(-10, 10))
    step = draw(st.sampled_from([1, 2]))
    frame.index = pd.RangeIndex(start, start + row_count * step, step, name="row")
    feature_order = draw(st.permutations(names))
    domain = DomainConfig.from_dict(
        {
            "features": {name: features[name] for name in feature_order},
            "features_categories": categories,
            "preprocessing": {
                "continuous_binning": draw(st.integers(2, 32)),
                "ordinal": {"unobserved_categories": "ignore"},
                "nominal": {"unobserved_categories": "ignore"},
            },
        }
    )
    return frame, domain


class DomainConfigFactory:
    """Factory for creating test DomainConfig instances."""

    @classmethod
    def create(cls, features: dict, **preprocessing_opts: dict) -> DomainConfig:
        """Create DomainConfig with specified features and preprocessing options."""
        config_dict = {"features": features, "preprocessing": preprocessing_opts}
        return DomainConfig.from_dict(config_dict)
