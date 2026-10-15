"""Test that full-dataset ranges and categories give samples consistent encodings."""

from __future__ import annotations

import json

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hypothesis import example, given, settings
from hypothesis import strategies as st

from privacypark.datatypes import ContinuousEncoderType, DomainConfig, NominalEncoderType
from privacypark.generators.columns import restore_dtypes
from privacypark.generators.preprocessing import (
    domain_rows,
    domain_summary,
    get_domain_from_preprocessor,
    inverse_transform_data,
    population_types,
    transform_data,
)
from privacypark.modules.generation.validation import validate_sample

from tests.generators.preprocessing.factories import DomainConfigFactory, encode, preprocessing_cases


def test_domain_ranges_and_categories() -> None:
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
        "x": {"min": -1, "max": 7, "integer": True, "decimals": 0},
        "size": {"categories": ["s", "m", "l"]},
        "colour": {"categories": ["red", "blue"]},
    }
    assert rows.to_dict("list") == {"x": [-1.0, 7.0, -1.0], "size": ["s", "m", "l"], "colour": ["red", "blue", "red"]}


def test_summary_numeric_precision() -> None:
    full = pd.DataFrame({"age": [20, None, 30], "lab": [1.5, 2.25, None], "ratio": [1 / 3, 0.5, 1.0]})
    config = DomainConfigFactory.create(dict.fromkeys(full.columns, "continuous"))

    summary = domain_summary(full, config)

    assert [(summary[column]["integer"], summary[column]["decimals"]) for column in full] == [
        (True, 0),
        (False, 2),
        (False, None),
    ]


@pytest.mark.parametrize(("value", "decimals"), [(1_000_000_000_000.25, 2), (np.nextafter(1.0, 2.0), None)])
def test_fractional_precision(value: float, decimals: int | None) -> None:
    data = pd.DataFrame({"x": [value]})
    summary = domain_summary(data, DomainConfigFactory.create({"x": "continuous"}))

    restored, dtypes = population_types(data, data.dtypes, summary)

    assert summary["x"]["decimals"] == decimals
    assert not summary["x"]["integer"]
    assert dtypes["x"] == np.dtype("float64")
    pd.testing.assert_frame_equal(restored, data)


@pytest.mark.parametrize(
    ("population", "bounds", "expected"),
    [
        ([1, 2], [0.5, 2.5], [1, 2]),
        ([1, 2], [-1.5, 4.5], [-1, 4]),
        ([0.1, 0.2], [0.05, 0.25], [0.1, 0.2]),
        ([-0.2, -0.1], [-0.25, -0.05], [-0.2, -0.1]),
        ([0.07, 0.14], [0.07, 0.14], [0.07, 0.14]),
        ([0.2], [np.nextafter(0.1, 1), np.nextafter(0.3, 0)], [0.2, 0.2]),
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_rounding_preserves_precision_and_bounds(population, bounds, expected, missing) -> None:
    full = pd.DataFrame({"x": population + ([None] if missing else [])})
    config = DomainConfig.from_dict({"features": {"x": "continuous"}, "features_bounds": {"x": bounds}})
    summary = domain_summary(full, config)
    decoded = pd.DataFrame({"x": bounds + ([np.nan] if missing else [])})

    rounded, dtypes = population_types(decoded, full.dtypes, summary)
    restored, failed = restore_dtypes(rounded, dtypes)

    assert not failed
    np.testing.assert_allclose(restored["x"].dropna().to_numpy(dtype=float), expected)
    assert restored["x"].isna().sum() == int(missing)
    assert restored["x"].dropna().between(*bounds).all()
    decimals = summary["x"]["decimals"]
    pd.testing.assert_series_equal(rounded["x"], rounded["x"].round(decimals))


def test_numeric_text_bounds_preserve_labels() -> None:
    full = pd.DataFrame({"x": ["2", "10", "3", None], "label": ["002", "010", "003", "002"]})
    config = DomainConfigFactory.create({"x": "continuous", "label": "nominal"})

    summary = json.loads(json.dumps(domain_summary(full, config)))
    rows = domain_rows(summary)
    encoded, processor = transform_data(full, config, "passthrough", "minmax", summary=summary)
    decoded = inverse_transform_data(encoded, processor)

    assert rows["x"].tolist() == [2, 10, 2]
    assert rows["label"].tolist() == ["002", "010", "003"]
    np.testing.assert_allclose(decoded["x"], [2, 10, 3, np.nan])
    assert decoded["label"].tolist() == full["label"].tolist()


def test_json_preserves_numeric_text_bounds() -> None:
    csv_data = StringIO("x,label\n100000000000000000000,a\n90000000000000000000,b\n2e20,c\n")
    full = pd.read_csv(csv_data, float_precision="round_trip")
    config = DomainConfigFactory.create({"x": "continuous", "label": "nominal"})
    validate_sample(full, Path("numeric.csv"), config)

    summary = json.loads(json.dumps(domain_summary(full, config)))
    rows = domain_rows(summary)
    encoded, processor = transform_data(full, config, "passthrough", "minmax", summary=summary)

    assert (rows["x"].min(), rows["x"].max()) == (9e19, 2e20)
    np.testing.assert_allclose(inverse_transform_data(encoded, processor)["x"], [1e20, 9e19, 2e20])


@pytest.mark.parametrize("nominal_encoder", ["OrdinalEncoder", "passthrough"])
@pytest.mark.parametrize("continuous_encoder", ["minmax", "kbin", "passthrough"])
@settings(max_examples=30, deadline=None)
@given(case=preprocessing_cases(), sample_rows=st.integers(1, 20))
@example(
    case=(
        pd.DataFrame({"value": [0.0, 5.0, 9.0], "label": ["a", "b", "c"]}),
        DomainConfigFactory.create({"value": "continuous", "label": "nominal"}),
    ),
    sample_rows=1,
)
def test_encoding_does_not_depend_on_sample_size(
    case: tuple[pd.DataFrame, DomainConfig],
    sample_rows: int,
    nominal_encoder: NominalEncoderType,
    continuous_encoder: ContinuousEncoderType,
) -> None:
    full, config = case
    summary = json.loads(json.dumps(domain_summary(full, config), allow_nan=False))
    sample = full.iloc[:sample_rows, :]

    full_encoded, full_encoder = transform_data(full, config, nominal_encoder, continuous_encoder, summary=summary)
    sample_encoded, sample_encoder = transform_data(
        sample, config, nominal_encoder, continuous_encoder, summary=summary
    )

    pd.testing.assert_frame_equal(sample_encoded, full_encoded.iloc[:sample_rows, :], check_dtype=False)
    pd.testing.assert_frame_equal(sample_encoder.transform(full), full_encoder.transform(full))
    if continuous_encoder == "kbin" and nominal_encoder == "OrdinalEncoder":
        assert get_domain_from_preprocessor(sample_encoder) == get_domain_from_preprocessor(full_encoder)


def test_json_preserves_types_and_order() -> None:
    full = pd.DataFrame(
        {"x": [0.1, np.nextafter(1.0, 2.0)], "flag": [True, False], "code": [2, 1], "label": ["001", "é"]}
    )
    config = DomainConfigFactory.create({"x": "continuous", "flag": "nominal", "code": "nominal", "label": "nominal"})
    summary = domain_summary(full, config)

    restored = json.loads(json.dumps(summary, allow_nan=False))

    assert list(restored) == list(full.columns)
    assert restored == {
        "x": {"min": 0.1, "max": np.nextafter(1.0, 2.0), "integer": False, "decimals": None},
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
