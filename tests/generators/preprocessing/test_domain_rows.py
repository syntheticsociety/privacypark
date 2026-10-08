"""Test that full-dataset ranges and categories give samples consistent encodings."""

from __future__ import annotations

import json

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from privacypark.datatypes import DomainConfig
from privacypark.generators.preprocessing import (
    domain_rows,
    domain_summary,
    get_domain_from_preprocessor,
    inverse_transform_data,
    transform_data,
)
from privacypark.modules.generation.validation import validate_sample

from tests.generators.preprocessing.factories import DataFrameFactory, DomainConfigFactory, encode


def test_domain_rows_include_ranges_and_categories() -> None:
    full = pd.DataFrame(
        {"x": [3.0, np.nan, -1.0, 7.0], "size": ["s", "m", "s", "s"], "colour": ["red", "red", "blue", np.nan]}
    )
    config = DomainConfig.from_dict(
        {
            "features": {"x": "continuous", "size": "ordinal", "colour": "nominal"},
            "features_categories": {"size": ["s", "m", "l"]},
        }
    )

    summary = domain_summary(full, config)
    rows = domain_rows(summary)

    assert summary == {
        "x": {"min": -1, "max": 7},
        "size": {"categories": ["s", "m", "l"]},
        "colour": {"categories": ["red", "blue"]},
    }
    assert rows.to_dict("list") == {"x": [-1.0, 7.0, -1.0], "size": ["s", "m", "l"], "colour": ["red", "blue", "red"]}


def test_numeric_text_bounds_preserve_labels() -> None:
    full = pd.DataFrame({"x": ["2", "10", "3", None], "label": ["002", "010", "003", "002"]})
    config = DomainConfigFactory.create({"x": "continuous", "label": "nominal"})

    rows = domain_rows(json.loads(json.dumps(domain_summary(full, config))))
    encoded, processor = transform_data(full, config, "passthrough", "minmax", fit_on=rows)
    decoded = inverse_transform_data(encoded, processor)

    assert rows["x"].tolist() == [2, 10, 2]
    assert rows["label"].tolist() == ["002", "010", "003"]
    np.testing.assert_allclose(decoded["x"], [2, 10, 3, np.nan])
    assert decoded["label"].tolist() == full["label"].tolist()


def test_json_preserves_numeric_text_bounds() -> None:
    source = StringIO("x,label\n100000000000000000000,a\n90000000000000000000,b\n2e20,c\n")
    full = pd.read_csv(source, float_precision="round_trip")
    config = DomainConfigFactory.create({"x": "continuous", "label": "nominal"})
    validate_sample(full, Path("numeric.csv"), config)

    rows = domain_rows(json.loads(json.dumps(domain_summary(full, config))))
    encoded, processor = transform_data(full, config, "passthrough", "minmax", fit_on=rows)

    assert (rows["x"].min(), rows["x"].max()) == (9e19, 2e20)
    np.testing.assert_allclose(inverse_transform_data(encoded, processor)["x"], [1e20, 9e19, 2e20])


@pytest.mark.parametrize(
    ("nominal_encoder", "continuous_encoder"),
    [("OrdinalEncoder", "kbin"), ("OrdinalEncoder", "minmax"), ("passthrough", "passthrough")],
)
def test_encoding_does_not_depend_on_sample_size(nominal_encoder, continuous_encoder) -> None:
    full = DataFrameFactory.mixed(n_rows=500)
    config = DomainConfigFactory.mixed()
    rows = domain_rows(domain_summary(full, config))

    small_encoder, large_encoder = (
        transform_data(full.sample(n, random_state=0), config, nominal_encoder, continuous_encoder, fit_on=rows)[1]
        for n in (10, 200)
    )

    pd.testing.assert_frame_equal(small_encoder.transform(full), large_encoder.transform(full))
    if continuous_encoder == "kbin":
        assert get_domain_from_preprocessor(small_encoder) == get_domain_from_preprocessor(large_encoder)
        assert get_domain_from_preprocessor(small_encoder)["nominal_as_ordinal_auto__nominal"] == 4


def test_json_preserves_types_and_column_order() -> None:
    full = pd.DataFrame(
        {"x": [0.1, np.nextafter(1.0, 2.0)], "flag": [True, False], "code": [2, 1], "label": ["001", "é"]}
    )
    config = DomainConfigFactory.create({"x": "continuous", "flag": "nominal", "code": "nominal", "label": "nominal"})
    summary = domain_summary(full, config)

    restored = json.loads(json.dumps(summary, allow_nan=False))

    assert list(restored) == list(full.columns)
    assert restored == {
        "x": {"min": 0.1, "max": np.nextafter(1.0, 2.0)},
        "flag": {"categories": [True, False]},
        "code": {"categories": [2, 1]},
        "label": {"categories": ["001", "é"]},
    }
    pd.testing.assert_frame_equal(domain_rows(restored), full)


def test_domain_includes_absent_nominal_categories() -> None:
    config = DomainConfig.from_dict(
        {
            "features": {"colour": "nominal", "x": "continuous"},
            "features_categories": {"colour": ["red", "green", "blue"]},
        }
    )
    full = pd.DataFrame({"colour": ["red", "green", "red"], "x": [0.0, 1.0, 2.0]})

    _, processor = encode(full, config, "OrdinalEncoder", "kbin")

    assert get_domain_from_preprocessor(processor)["nominal_as_ordinal_auto__colour"] == 3


def test_missing_labels_use_unknown_code() -> None:
    full = pd.DataFrame({"cat": ["a", np.nan, "b", "a"], "x": [0.0, 1.0, 2.0, 3.0]})
    config = DomainConfigFactory.create({"cat": "nominal", "x": "continuous"})

    encoded, processor = encode(full, config, "OrdinalEncoder", "minmax")

    assert encoded["nominal_as_ordinal_auto__cat"].tolist() == [0, -1, 1, 0]
    assert inverse_transform_data(encoded, processor)["cat"].isna().tolist() == [False, True, False, False]
