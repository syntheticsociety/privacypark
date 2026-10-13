from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from privacypark.datatypes import DomainConfig
from privacypark.generators.preprocessing import get_bounds_from_preprocessor, inverse_transform_data

from tests.generators.preprocessing.factories import encode


def test_passthrough_clamps_each_column_and_records_the_share() -> None:
    source = pd.DataFrame({"value": [10.0, 20.0, 30.0], "label": [100, 200, 300], "other": [-5.0, 5.0, np.nan]})
    domain = DomainConfig.from_dict({"features": {"other": "continuous", "label": "nominal", "value": "continuous"}})
    encoded, processor = encode(source, domain, "passthrough", "passthrough")
    generated = pd.DataFrame(
        {
            "passthrough_extra__other": [-np.inf, -5.0, 0.0, 5.0, np.inf, 2.0],
            "passthrough_extra__value": ["0", "10", "20", "30", "40", None],
            "passthrough__label": ["-1000", "100", "200", "300", "1000", "200"],
        },
        index=[10, 20, 30, 40, 50, 60],
    )
    unchanged = generated.copy(deep=True)
    metadata = {"epoch": 7}

    decoded = inverse_transform_data(generated, processor, metadata=metadata)

    expected = pd.DataFrame(
        {
            "value": [10.0, 10.0, 20.0, 30.0, 30.0, np.nan],
            # Unknown nominal labels become missing values, not the nearest known label.
            "label": [np.nan, 100, 200, 300, np.nan, 200],
            "other": [-5.0, -5.0, 0.0, 5.0, 5.0, 2.0],
        },
        index=generated.index,
    )
    pd.testing.assert_frame_equal(decoded, expected)
    pd.testing.assert_frame_equal(generated, unchanged)
    assert metadata == {
        "epoch": 7,
        "passthrough_clamped_share": {"other": 2 / 6, "value": 2 / 5},
        "minmax_clamped_share": {},
        "passthrough_unknown_label_share": {"label": 2 / 6},
    }

    inverse_transform_data(encoded, processor, metadata=metadata)  # each decode replaces the shares

    assert metadata["passthrough_clamped_share"] == {"other": 0.0, "value": 0.0}
    assert metadata["passthrough_unknown_label_share"] == {"label": 0.0}


def test_constant_fully_missing_and_empty_input() -> None:
    source = pd.DataFrame({"constant": [7.0, 7.0, np.nan], "empty": [np.nan, np.nan, np.nan]})
    domain = DomainConfig.from_dict({"features": dict.fromkeys(source.columns, "continuous")})
    encoded, processor = encode(source, domain, "passthrough", "passthrough")
    generated = pd.DataFrame(
        {
            "passthrough_extra__constant": [-np.inf, 7.0, np.inf, np.nan],
            "passthrough_extra__empty": [100.0, -100.0, np.nan, 0.0],
        }
    )
    metadata = {}

    decoded = inverse_transform_data(generated, processor, metadata=metadata)

    pd.testing.assert_frame_equal(
        decoded, pd.DataFrame({"constant": [7.0, 7.0, 7.0, np.nan], "empty": [100.0, -100.0, np.nan, 0.0]})
    )
    assert metadata["passthrough_clamped_share"] == {"constant": 2 / 3, "empty": 0.0}

    assert inverse_transform_data(encoded.iloc[:0], processor, metadata=metadata).empty
    assert metadata["passthrough_clamped_share"] == {}


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64"])
def test_passthrough_round_trip_keeps_missing_values(dtype: str) -> None:
    source = pd.DataFrame({"value": pd.Series([1, None, 3], dtype=dtype)})
    domain = DomainConfig.from_dict({"features": {"value": "continuous"}})
    encoded, processor = encode(source, domain, "passthrough", "passthrough")

    decoded = inverse_transform_data(encoded, processor)

    pd.testing.assert_frame_equal(decoded, source.astype(float))


def test_text_passthrough_restores_original_labels() -> None:
    # CSV reads integers with missing values as floats.
    full = pd.read_csv(io.StringIO("code,ratio,flag\n1000,0.5,True\n,1.5,False\n3000,0.5,True\n"))
    domain = DomainConfig.from_dict({"features": dict.fromkeys(full.columns, "nominal")})
    encoded, processor = encode(full, domain, "passthrough", "minmax")

    assert encoded.iloc[0].tolist() == ["1000", "0.5", "True"]
    assert pd.isna(encoded["passthrough__code"].iloc[1])
    # Integer labels must match the floats used when fitting.
    integers = processor.transform(pd.DataFrame({"code": [3000], "ratio": [1.5], "flag": [False]}))
    assert integers.iloc[0].tolist() == ["3000", "1.5", "False"]

    decoded = inverse_transform_data(encoded, processor)

    assert decoded["code"].iloc[[0, 2]].tolist() == [1000.0, 3000.0]
    assert pd.isna(decoded["code"].iloc[1])
    assert decoded["ratio"].tolist() == [0.5, 1.5, 0.5]
    assert decoded["flag"].tolist() == [True, False, True]


def test_passthrough_bounds_sort_numeric_labels_as_text() -> None:
    source = pd.DataFrame({"category": [1, 2, 10, 1]})
    domain = DomainConfig.from_dict({"features": {"category": "nominal"}})

    encoded, processor = encode(source, domain, "passthrough", "passthrough")

    assert encoded["passthrough__category"].tolist() == ["1", "2", "10", "1"]
    assert get_bounds_from_preprocessor(encoded, processor) == {
        "passthrough__category": {"categories": ["1", "10", "2"]}
    }
    pd.testing.assert_frame_equal(inverse_transform_data(encoded, processor), source)


def test_unknown_labels_become_missing_and_are_counted() -> None:
    source = pd.DataFrame({"code": [1, 2, 3], "x": [0.0, 1.0, 2.0]})
    domain = DomainConfig.from_dict({"features": {"code": "nominal", "x": "continuous"}})
    _, processor = encode(source, domain, "passthrough", "passthrough")
    generated = pd.DataFrame(
        {"passthrough_extra__x": [0.0, 0.0, 0.0, 0.0], "passthrough__code": ["2", "_RARE_", "2.5", np.nan]}
    )
    metadata = {}

    decoded = inverse_transform_data(generated, processor, metadata=metadata)

    assert decoded["code"].iloc[0] == 2
    assert decoded["code"].iloc[1:].isna().all()
    assert metadata["passthrough_unknown_label_share"] == {"code": 2 / 3}
