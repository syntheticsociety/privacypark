import numpy as np
import pandas as pd
import pytest

from privacypark.datatypes import DomainConfig
from privacypark.generators.preprocessing import inverse_transform_data, transform_data


def test_passthrough_clamps_each_column_and_records_the_share() -> None:
    source = pd.DataFrame({"value": [10.0, 20.0, 30.0], "label": [100, 200, 300], "other": [-5.0, 5.0, np.nan]})
    domain = DomainConfig.from_dict({"features": {"other": "continuous", "label": "nominal", "value": "continuous"}})
    encoded, processor = transform_data(source, domain, "passthrough", "passthrough")
    generated = pd.DataFrame(
        {
            "passthrough_extra__other": [-np.inf, -5.0, 0.0, 5.0, np.inf, 2.0],
            "passthrough_extra__value": ["0", "10", "20", "30", "40", None],
            "passthrough__label": [-1000, 100, 200, 300, 1000, 200],
        },
        index=[10, 20, 30, 40, 50, 60],
    )
    unchanged = generated.copy(deep=True)
    metadata = {"epoch": 7}

    decoded = inverse_transform_data(generated, processor, metadata=metadata)

    expected = pd.DataFrame(
        {
            "value": [10.0, 10.0, 20.0, 30.0, 30.0, np.nan],
            "label": [-1000, 100, 200, 300, 1000, 200],  # nominal columns are not clamped
            "other": [-5.0, -5.0, 0.0, 5.0, 5.0, 2.0],
        },
        index=generated.index,
    )
    pd.testing.assert_frame_equal(decoded, expected)
    pd.testing.assert_frame_equal(generated, unchanged)
    assert metadata == {"epoch": 7, "passthrough_clamped_share": {"other": 2 / 6, "value": 2 / 5}}

    inverse_transform_data(encoded, processor, metadata=metadata)  # each decode replaces the shares

    assert metadata["passthrough_clamped_share"] == {"other": 0.0, "value": 0.0}


def test_constant_fully_missing_and_empty_input() -> None:
    source = pd.DataFrame({"constant": [7.0, 7.0, np.nan], "empty": [np.nan, np.nan, np.nan]})
    domain = DomainConfig.from_dict({"features": dict.fromkeys(source.columns, "continuous")})
    encoded, processor = transform_data(source, domain, "passthrough", "passthrough")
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
    encoded, processor = transform_data(source, domain, "passthrough", "passthrough")

    decoded = inverse_transform_data(encoded, processor)

    pd.testing.assert_frame_equal(decoded, source.astype(float))
